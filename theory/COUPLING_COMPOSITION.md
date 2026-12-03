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
with several non-neighbors, on which the phase limit admits only the lost
partner. The law still links every compatible non-neighbor: on six or seven
members the supplied phase arrangement leaves one. This section is algebra
on the recorded rules of the default selector, Coherence (IL), Resonance
(RA) and Coupling (UM). The derivations used no engine call, and the same
arithmetic reproduces the recorded phase steps of the triangle exactly. The
proposal kernel has also been read on idealized rings of five to nine
members, without committing a stage, and reproduced the window table. No
retained control records that reading. The
[index and base-choice controls](../tests/operators/test_ring_loss_selector_band.py)
read the Sense Index and the selector's base choice on idealized rings of
five to eight members, with a three-member counter-case, and the stored
index of the retained four-support record. They execute no operator. An
[arithmetic model](../tests/operators/_ring_loss_executed_model.py) of the
executed path imports no engine code, replays the retained joint repair
record and holds the predictions of [the executed band](#ring-executed-band).
The [evaluation](#ring-loss-evaluation) treated all of this as prior
information and then executed the law on the declared rings.

**Premises.** A ring of `n ≥ 5` members has unit phase winding, so
neighboring phases differ by `δ = 2π/n`. One relation is removed. Both of
its endpoints execute Resonance and request Coupling, and the other phases
stay at their ring values during the batch. The factors are the defaults.
Resonance moves a member toward the circular mean of its compatible
neighbors by `κ = 1/(4π)`. Coupling pushes by `p = UM_theta_push = 1/(π+1)`.
The phase limit is `π/2` and the link threshold is `π/(π+1)`.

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
| 6 | 1.4466 | Only the lost relation, at score 0.7698 for equal endpoints. The margin allows a combined form dissimilarity and Sense Index difference of 0.0448. |
| 7 | 1.2399 | Only the lost relation, at score 0.8027. The margin allows 0.176. |
| 8 | 1.0849 | The lost relation at 0.8273. A second neighbor now passes the phase limit at 1.4210 rad and scores 0.7738 for equal values, so chords can appear. |

For `n ≤ 7` every second neighbor is beyond the phase limit at the stage
snapshot, where the candidates are taken, and at return, so no chord is
admitted. Under the assumed requests, six and seven members are therefore
predicted to regain the removed adjacency and no other edge. With five
members the pair is still a candidate at the snapshot, 1.4566 rad apart,
and exceeds the limit at return: the stage executes and writes phases,
capacities and pressures, and only the edge is omitted. As in the triangle,
the endpoint is the presence of that pair at return: its weight is the
score of the table, not the weight that the removed edge had, and both
endpoints and their remaining neighbors have moved. It is not restoration
of the former relation, and no identity criterion for the ring is assessed.
The five-member ring used in the
[native foundation account](nodal/NATIVE_FOUNDATIONAL_ACCOUNT.md#native-foundation-scope-decision)
is predicted not to regain a lost relation under this operator law. That
account concerns a different law, state and perturbation, and the two
statements are not comparable without a derived connection.

<a id="ring-path-closure"></a>
### An earlier closure of a path with ring phases

Closing such a path by Coupling is not new. A
[single default Coupling stage](nodal/FORCED_PHASE_LOCKING.md#prospective-default-coupling-event-and-policy-control)
on one end of a five-node path with phase steps `2π/5` added exactly the
edge to the other end and left a cycle of winding one. Lowering the
candidate's Sense Index, or disabling functional links, suppressed that
edge. The event had one supplied target and no Resonance, so its closing gap
was `δ(1 + q) = 1.4083` rad. Under the present law each endpoint's Resonance
first moves it toward its remaining neighbor and both endpoints then push,
which gives the 1.7359 rad of the table. The arithmetic is the same and the
outcomes are opposite: that path closed, and five members under this law do
not. The controls of that earlier event are retired with their sources, and
this section uses only its arithmetic.

In both cases the phase arrangement is supplied. In the exact model the
proposals and merges of Coupling keep a common phase semicircle, so
[they generate no winding from one](nodal/FORCED_WINDING_AND_WRITERS.md#33-a-common-phase-semicircle-obstructs-winding-generation-by-the-existing-maps),
and a path with ring phases lies outside that class from the start. That
owner does not cover the phase step of Resonance, which this law also
executes.

<a id="ring-loss-sense-index"></a>
### The loss is local in the Sense Index

The window assumes that both endpoints request. The retained law reads that
from a graph label: it monitors only members of degree one. The loss is also
visible in state that the native selector reads.

The [Sense Index](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#sense-index-definition-information-loss-and-consumers)
of a member is `α·u + β·(1 − disp) + γ·(1 − ρ)`, clipped to the unit
interval. Here `u` is its capacity divided by the largest capacity in the
population, `ρ` is the magnitude of its stored pressure divided by the
largest one, and `disp` is the wrapped distance from its phase to the
circular mean of its neighbors, divided by `π`. The default weights are
`α = π/(π+1)`, `β = π/(π+1)²` and `γ = 1/(π+1)²`. Besides the two population
maxima, the index of a member reads only its own stored capacity, pressure
and phase and the phases of its own neighbors. With stored capacity and
pressure held, removing one relation can therefore change the index only at
its two endpoints, on any support.

The retained four-support record shows this on the triangle. Its result XML
stores the index of each member at the start of every arm, and the
[index and base-choice controls](../tests/operators/test_ring_loss_selector_band.py)
read it. In each cut arm the member that keeps both relations holds exactly
its intact value, and the six endpoint values change by between −0.0076 and
+0.0074.

On a ring with unit winding the change has one sign and one size. For
`n ≥ 5` the two neighbors of a member sit at `±δ` and their circular mean is
its own phase, so `disp = 0`. An endpoint of the removed relation keeps one
neighbor at `δ`, so `disp = δ/π = 2/n`. Its index falls by

`β·2/n`: 0.0733, 0.0611, 0.0523 and 0.0458 for five to eight members.

The same controls check this drop, and its absence at every other member,
on idealized rings. The statement needs `n ≥ 5`. In a three-member ring with
unit winding the index rises, which the controls also check. With four
members the neighbor resultant vanishes and its direction is rounding noise;
no control covers that case. The statement also needs the stored pressure to
be held. A pressure refresh after the loss could move the population
maximum, and with it the index of every member.

<a id="ring-selector-band"></a>
### A band in which the selector answers the loss

The law refreshes the stored index of every member from the stored
capacities, pressures and phases at the start of its batch. The
[default selector](../src/tnfr/dynamics/selectors.py) then fixes the base
choice of every member from that stored index before the first dispatch. It
chooses Coherence when the index is at or above `si_hi = 0.5`. Strictly
between `si_lo = 0.25` and `si_hi` it chooses Resonance when `ρ` is at most
`dnfr_hi = 0.133`, and Transition (NAV) above that. At or below `si_lo` it
chooses Mutation (ZHIR), or Dissonance (OZ) when `ρ` exceeds `dnfr_hi`.

Write `S = α·u + β + γ·(1 − ρ)` for the index of a ring member while the ring
is intact. After one loss its two endpoints hold `S − β·2/n`. Consider
members that share `u` and a `ρ` of at most `dnfr_hi`, in a population whose
holders of the capacity maximum and of the pressure maximum choose
Coherence. The first always does. When `S` exceeds `si_lo + β·2/n`, these
members fall in one of three positions.

| Position of `S` | Intact ring | After one loss | What detects the loss |
| --- | --- | --- | --- |
| Below the band: `si_lo + β·2/n < S < si_hi` | Resonance at every such member | Resonance at every such member | Only the degree-one condition. Without it these members request while the ring is intact, whenever their Resonance changes their form. |
| Inside the band: `si_hi ≤ S < si_hi + β·2/n` | Coherence at every such member | Resonance at the two endpoints, Coherence at the others | The selector. The degree-one condition is not consumed. |
| Above the band: `S ≥ si_hi + β·2/n` | Coherence at every such member | Coherence at every such member | Nothing. No member executes Resonance, no request arises under either rule and the relation stays absent. |

At or below `si_lo + β·2/n` a loss takes its endpoints to the low branch of
the selector, and at or below `si_lo` every such member is there. That range
is not considered further.

In relative capacity the band is `u_0 ≤ u < u_0 + 2/(n(π+1))`, with
`u_0 = (si_hi − β − γ(1 − ρ))/α`. At `ρ = 0.1` this is `0.3486 ≤ u < 0.4451`
for five members, `0.3486 ≤ u < 0.4290` for six and `0.3486 ≤ u < 0.4175`
for seven. Printed bounds are rounded inward throughout this section. The
controls cited above read these positions as base choices on idealized
rings. The band is a property of the configured thresholds and weights, and
it derives neither.

**What the band asks of the population.** Two limits follow from the
[node-wise bound](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#sense-index-capacity-bound)
of the selector owner. The member that holds the largest capacity has base
choice Coherence whatever its neighborhood, and a population of equal
capacities chooses Coherence everywhere. A ring of equal capacities, with no
larger capacity elsewhere in the population, is therefore above the band and
cannot answer a loss. For six members at `ρ = 0.1` the band asks for a
largest capacity between 2.34 and 2.86 times that of the members, and
Resonance at the endpoints asks for a largest stored pressure at least 7.52
times theirs. Both maxima are read over the whole graph, so their holder
need not belong to the ring. This is the
[graph-global control dependency](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#sense-index-definition-information-loss-and-consumers)
of the index. A node with no relation to the ring can move its members into
or out of the band, and the selector is
[not an autonomous realization](NATIVE_OPERATOR_DYNAMICS.md#native-selector-environment-inputs)
on the ring's own state.

A holder outside the ring is also a non-neighbor of every member, hence a
link candidate of a requesting endpoint whenever its phase is inside the
limit. Alone, with both maxima, it has index `α + β = 0.942`. For six
members at `ρ = 0.1` in the band with silence afterwards, derived below,
that is between 0.42 and 0.48 above the index that the score reads at an
endpoint. For equal forms the score admits such a difference up to a final
gap of 0.77 to 0.85 rad. An outside holder must therefore end more than
0.85 rad from both endpoints, or differ in form, or be excluded from the
candidates. Otherwise the stage adds a second edge. The holders of the two
maxima belong to the prepared population, whether or not they are ring
members.

The acquired triangle is not a ring of this kind. A and C behave like
members below the band: in the same record they executed Resonance and
changed form in every arm, the intact one included, with stored indices
between 0.29 and 0.38. Without the degree-one condition both would have
requested on the intact triangle.

**What the band supplies to the window.** Native Coherence writes only the
stored pressure of its own member. When every member other than the two
endpoints executes Coherence, the other phases and forms keep their values
during the batch, which is the phase premise of the window. The two endpoint
Resonances read disjoint neighborhoods for `n ≥ 5`, and every base choice is
fixed before the first dispatch. The nodal state and the support at batch
return then do not depend on the order of the nodes. Below the band the
neighbors also execute Resonance, and the order enters. The requests still
need the form contrast below, and what executes passes the conditions of
[the executed path](#ring-executed-band).

**Forms.** The request and the link ask opposite things of the forms. A
member requests only if its own Resonance changes its represented form, so
each endpoint needs a remaining neighbor with a different form. The link
score is `½(1 − gap/π) + ¼(1 − d) + ¼(1 − |ΔSi|)`. Here `gap` is the final
separation of the pair, `d` is the form difference
`|x_a − x_b|/(|x_a| + |x_b|)` of the two endpoints after their Resonance,
and `ΔSi` is the difference of their indices. A margin `m` of the
equal-value score over the threshold therefore allows `d + |ΔSi| ≤ 4m`, which
is the allowance of the table. In the band the two endpoints hold the same
index when they share `u` and `ρ`, which leaves the whole allowance to `d`:
0.0448 for six members and 0.176 for seven. In real arithmetic a ring whose
forms are all equal sets no request, although its two endpoints execute
Resonance. [Rounding can set one](#ring-executed-band).

**The holder's own relations.** For six or seven members, a relation
incident to the member that holds the largest capacity is not regained. That
member's base choice stays Coherence, so only the other endpoint requests.
The single-target stage ends `δ[1 + κ + q(1 − κ)]` apart, 1.2469 rad for six
members. That allows 0.172, while the two indices differ by more than 0.35.
For seven members the figures are 1.0688 rad, 0.285 and 0.36. If the
capacity maximum is a ring member, two of the `n` relations are in this
class.

**Silence afterwards.** Silence in the next batch asks every member to be at
or above `si_hi` again. The stage leaves the gap `g_n` at the re-created
pair, `δ(1 − κ)(1 − p)` at each endpoint's other relation,
`δ[1 + q(1 − κ)]` at the next relation on each side and `δ` elsewhere. These
sum to one turn. Each endpoint's capacity is multiplied by `1 + 1/(8π)` by
its Resonance, when the form of its neighbor exceeds `1e-9` in magnitude, and
blended back toward that neighbor's by `1/(4π)` in the stage: a net factor
1.0366 between equal capacities. Its stored pressure is multiplied by
`1 − (1 − gap/π)/(2π)` at its final gap to that neighbor, 0.878 for six
members and 0.873 for seven, while Coherence multiplies every other one by
`π/(π+1)`. With these writes the lowest index of the next batch belongs to
the endpoints' other neighbors, and the lower edge of the band rises to
`u = 0.3652` for six members and `0.3628` for seven at `ρ = 0.1`.

For six members with `0.3652 ≤ u < 0.4290` at `ρ = 0.1` the algebra
therefore predicts four base choices and one stage in sequence: Coherence
at every member of the intact ring, Resonance at the two endpoints after one
loss, the single re-created pair, and Coherence at every member afterwards.
The prediction holds for a relation between two members of the band, with
the form conditions above and with no outside candidate inside the phase
limit.

<a id="ring-winding-reading"></a>
### Reading the winding sector across the loss

The [declared-cycle winding reader](../src/tnfr/physics/winding_certificates.py)
gives the support and the phase arrangement an observation that does not
pass through the link score. On the intact ring it reports winding one with
a U3 margin of `π/2 − δ`. While the relation is absent the declared cycle
does not exist and the reading is undefined, which is not a winding of zero.
At return the gaps listed above sum to one turn and stay below `π`, so the
reading is winding one again, with a U3 margin of `π/2 − g_n`: 0.1242 rad for
six members and 0.3308 for seven. A chord would create further cycles, and
each needs its own declared reading.

This is an endpoint comparison across a support change. The loss removes the
cycle and the stage creates one, and
[the new period comes from the actual endpoint gap](nodal/FORCED_PHASE_LOCKING.md#the-new-period-comes-from-the-actual-endpoint-gap).
A sampled winding sector classifies a candidate phase arrangement. It is
[not a sufficient identity test](EMERGENT_ONTOLOGY.md#localized-identity-and-transport-on-a-supplied-support),
and no identity criterion for the ring is assessed here.

<a id="ring-repeated-loss"></a>
### A second loss of the same relation

One repair leaves the ring changed, and the same algebra bounds what a
second loss of that relation can do. Suppose both endpoints request again
with the other phases held. Write `G_k` for the separation of the pair after
the `k`-th stage and `s_k` for the gap between an endpoint and its remaining
neighbor. Then

`G_k = G_{k−1} + [2κ + p(1 − κ)]·s_{k−1}` and `s_k = (1 − κ)(1 − p)·s_{k−1}`,

from `G_0 = s_0 = δ`, so that `G_1` is the `g_n` of the table.

| Members | `G_1` (rad) | `G_2` (rad) | `G_3` (rad) |
| --- | --- | --- | --- |
| 6 | 1.4466, regained | 1.7254, beyond the limit | |
| 7 | 1.2399, regained | 1.4790, regained at score 0.7646 for equal endpoints | 1.6458, beyond the limit |

The requests are not assured either. Each answered loss multiplies the
endpoints' capacity by the net factor 1.0366 and leaves them closer in phase
to their remaining neighbor, `s_1` in place of `δ`, so a second loss lowers
their index by less. Their relative pressure has also risen, from the
prepared `ρ` to `1.157ρ` for six members and `1.150ρ` for seven. In terms of
the prepared `u`, at a prepared `ρ = 0.1`, the selector answers a second loss
only below `u = 0.3915` for six members and `0.3837` for seven. Resonance,
and not Transition, also needs a prepared `ρ` of at most 0.114. Three
predictions follow at `ρ = 0.1`.

- Six members with `0.3652 ≤ u < 0.4290` do not regain the relation a
  second time. Below 0.3915 the stage executes and the pair ends 1.7254 rad
  apart. Above it no member requests.
- Seven members with `0.3628 ≤ u < 0.3837` regain it a second time, with a
  U3 margin of 0.0918 rad and a form allowance of 0.024. Coherence at every
  member afterwards also needs `u ≥ 0.3728`. Below that the endpoints' other
  neighbors choose Resonance in the next batch.
- Seven members with `0.3837 < u < 0.4175` stay silent with the relation
  absent.

Two margins are thin. At six members the pair is inside the candidate gate
of the second stage by 0.0078 rad before it fails at return. At seven members
the second neighbor misses that gate by 0.003 rad, and its score for equal
values would pass the threshold. An evaluation counts both against its
declared numerical allowance.

These predictions assume that the selector decides the batch of the second
loss. With the default lag limits that needs a declared batch position, as
the next subsection states. A second loss elsewhere meets a ring that is no
longer uniform and is not derived here. Neither is the continuation after a
stage that leaves the pair absent.

<a id="ring-executed-band"></a>
### The band at the level of what executes

The band above is a statement about base choices. This subsection follows
the law from a base choice to what executes, and states the preparations for
which the four steps are predicted to execute. It was written before any
batch, operator or stage ran under this law on a ring with unit winding. The
reading is retained as an
[arithmetic model](../tests/operators/_ring_loss_executed_model.py) that
imports no engine code. Its
[controls](../tests/operators/test_ring_loss_executed_model.py) compare its
literals with the configured defaults and replay the retained
[joint repair record](#acquired-triangle-joint-repair). In the four arms of
the triangle every visit, request, phase, capacity, pressure, form, stored
index, score and weight agrees within `2e-14`. The same controls hold every
number of this subsection.

**From a base choice to an executed operator.** A batch refreshes the stored
index and adds one to both lag counters of every node. It forces Emission
(AL) where the first counter exceeds its limit, and otherwise Reception (EN)
where the second does. It then fixes the base choice of every other node and
visits the nodes in graph order: strict grammar first, direct dispatch
second. Under the strict policy that the law requires, grammar admits the
choice or raises. It never substitutes. The Mutation gate acts only on a
requested Mutation (ZHIR). In a batch that the selector decides, the
executed operator at every node is therefore its base choice, or the batch
stops with its prefix applied.

Four things can stop Coherence or Resonance on this path. A zero form with
an empty history fails the initiation rule. A destabilizer debt above two
fails the convergence rule for Resonance and Coupling. No other grammar rule
names an earlier operator for these three, so a member's history enters
only through that debt. Resonance needs a neighbor within `π/2`. Resonance
also keeps the identity of its member: it stops when the blend would reverse
the sign of the form, and when a neighbor with a larger form would replace
the member's kind label. The native dispatch applies no other precondition
of Coherence or Resonance.

**The stage.** The law refreshes the stored index again and calls one stage
on the requesters. Each requester needs a neighbor within the limit, a form
of magnitude at least 0.05, a capacity of at least 0.01 and the admission of
Coupling by the grammar. If one requester fails, the completed batch stays
without any Coupling. The link candidates of a requester are all the nodes
of the graph that are not its neighbors and lie within the limit at the
snapshot, isolated nodes included. That is the default candidate count. A
stored node sample would restrict it. The score reads the index refreshed
before the stage. New edges enter the support in the order of the nodes.
Coherence, Resonance, Coupling, the index and the selector
read no edge weight, so the weight of the re-created edge does not enter a
later batch or stage of the family below. Dissonance (OZ) reads it when it
propagates pressure, and no member of the family chooses Dissonance.

**The declared family.** Members share one capacity and one stored
pressure. `u` and `ρ` are those two values relative to the population
maxima.

| Coordinate | Condition | What it secures |
| --- | --- | --- |
| Policy | Strict grammar that raises, preconditions enabled, the default selector, thresholds, weights, factors and lag limits, functional links with the default candidate count and no stored node sample, hard clipping of the form | The path read above |
| Members | Six or seven, phases `2πk/n`, no kind label or one shared label, debt at most two | Unit winding, the identity gate of Resonance and the grammar |
| Relative capacity | `u_0 + c/(n(π+1)) ≤ u < u_0 + 2/(n(π+1))`, with `c = 1 − (1 − κ)(1 − 3p/2) = 0.4129` | Coherence while intact, Resonance at the two endpoints, Coherence at every member afterwards |
| Relative pressure | `ρ` below `dnfr_hi` | Resonance and not Transition (NAV) at the endpoints |
| Forms | One sign. Each endpoint differs from its remaining neighbor. After their Resonance the two endpoints have magnitude at least 0.05 and a relative difference `d` within the allowance, 0.0448 for six members and 0.176 for seven | The two requests, the Coupling floor and the link |
| Lag counters | Zero before the first batch | Three batches that the selector decides |
| Holders of the maxima | One node outside the ring holds both. Its form has the opposite sign, or is zero with a nonempty history | Coherence at the holder in every batch, and no link to it at any phase |

At `ρ = 0.1` the capacity band is `0.3652 ≤ u < 0.4290` for six members and
`0.3628 ≤ u < 0.4175` for seven. It is the upper 79% of the base-choice
band, of width `0.3832/n` at every pressure. Its lower edge is the Coherence
cut of an endpoint's other neighbor in the batch after the stage. Below it
that neighbor answers a loss that is already repaired.

Inside the family the model predicts four steps.

1. Intact batch. Coherence at every node. Every stored pressure contracts
   by the same factor, so `u`, `ρ` and every index keep their values.
2. Batch after the loss. Resonance at the two endpoints and Coherence at
   every other node. Each endpoint changes form and requests.
3. Stage. Both requesters are admitted. The only candidate of each inside
   the ring is the other endpoint, 1.2139 rad away at the snapshot for six
   members and 1.0405 for seven. The pair ends `g_n` apart and links at
   `1 − g_n/(2π) − d/4`. The two endpoints hold the same index at that
   moment, because both executed Resonance from equal values.
4. Following batch. Coherence at every node.

While the answer is in progress no other edge is added, every existing
relation stays inside the limit and no member other than the two endpoints
executes Resonance. The largest gap is `g_n`, at the re-created pair. If the
form conditions hold at every relation, the four steps follow the loss of
any one relation. Forms that alternate by a relative ±0.02 on six members
meet them: `d = 0.0136` and the link passes by 0.0078.

**Writes of one answer.** The two endpoints change form, kind label,
capacity, pressure and phase. An endpoint without a label acquires the label
of Resonance, and its form is stored from then on in the engine's serialized
representation, which the shared scalar reader returns as the same signed
value. Their other neighbors change phase. Every other node only has
its pressure contracted by its own Coherence. The repaired ring is not a
member of the family: its phases are no longer uniform and two capacities
have grown. [A second loss](#ring-repeated-loss) meets that ring.

**Order of the visits.** In the band, the nodal state and the support after
the batch and the stage do not depend on the order of the nodes. Coherence
reads and writes only the pressure of its own member. Each endpoint's
Resonance reads its one remaining neighbor, which executes Coherence. The
model gives one state for the 5040 orders of the seven nodes. Below the band
neighbors execute Resonance on each other's writes, and the same orders give
several states.

**Where the maxima sit.** Three layouts differ.

- *One node outside the ring holds both.* Its index is `α + β = 0.942`. It
  executes Coherence in every batch and its pressure contracts at the
  members' rate. It is a link candidate of a requester whenever its phase is
  inside the limit at the snapshot. With a form of the members' sign it
  links within about 0.8 rad of an endpoint. With a form of the opposite
  sign, or a zero form, the form term of its score vanishes and the index
  term is at most 0.144. Its score then stays below 0.644 at every phase,
  against a threshold of 0.7585. The holder is not kept out of the
  candidates. Its form keeps it out of the links.
- *One member holds both, or only the capacity maximum.* That member chooses
  Coherence in every state, because its index is at least `α`. Each of its
  own two relations is answered by one request and is not regained: for six
  members the pair ends 1.2469 rad apart with an allowance of 0.172, and the
  two indices differ by 0.39. The other `n − 2` relations are regained in
  the same capacity band.
- *One member holds only the pressure maximum.* Its index,
  `α·u + β·(1 − disp)`, has no pressure term. It chooses Coherence only for
  `u ≥ 0.4177`, which is above the whole seven-member band at `ρ = 0.1` and
  leaves the top 0.011 of the six-member band. Below that cut it executes
  Transition on the intact ring. Above it, the loss of one of its relations,
  or a stage that moves its phase, takes it to Transition. Transition writes
  that member's stored pressure toward its capacity with a jitter, which
  moves the pressure maximum and with it every index. This layout is outside
  the family and is not derived further.

**One request.** If only one endpoint's Resonance changes its form, that
endpoint alone requests. The pair then ends `δ[1 + 2κ + q(1 − κ)]` apart,
1.3302 rad for six members and 1.1402 for seven, and links with an allowance
of 0.119 and 0.240. The requests and the final gap tell this case from the
joint one.

Equal forms do not withhold a request reliably. In real arithmetic the
blend of two equal forms is that form. In binary64 it can differ in the last
place, and that difference is a changed form: it sets the request for 0.3333
and not for 0.3, and for about 15% of sampled values. A preparation declares
a nonzero contrast, and equal forms are not a control of the request rule.

**Five and eight members.** Five members end 1.7359 rad apart after two
requests and 1.5963 after one. Both exceed the phase limit of 1.5708,
whatever the capacities, pressures and forms. The stage executes and omits
the edge: this is the obstruction for five. A uniform ring of eight regains
the pair and, with alternating forms, also links each endpoint to a second
neighbor at a score of 0.764.

**Lag window.** With the default limits and zero counters the selector
decides three batches: intact, loss and return. In the fourth, Reception is
forced at every node. It writes forms and kind labels, so it leaves every
index and later base choice unchanged, and it changes the form contrast that
the request and the link read. A member without a label receives one from a
forced Reception. A later Resonance at a member that an earlier Resonance
labeled can then stop at the identity gate. One shared label avoids this.
Silence is therefore a property of the batches that the selector decides. A
preparation that consumes a batch, a longer horizon or a second loss in the
same run needs declared limits or reset counters, with the forced operators
in its derivation.

<a id="ring-admission"></a>
### Admission of a declared ring

[`run_ring_loss_response`](../src/tnfr/research/resonance_coupling.py) opens
the same batch, request and stage on a declared ring. Its admission reads
the support only. The caller names the members in ring order and the nodes
outside the ring. The graph must list exactly those nodes in that order,
which fixes the order of the visits. Every edge joins two consecutive
members, at most one of those relations is absent and an outside node has no
relation. A ring has at least five members, so the five-member control and
an eight-member ring are admitted like the family.

Supplied relations carry unit weight. At most one relation may carry another
weight, from the link threshold up to one. This is how a repaired ring
enters a further batch: the weight of a re-created relation is an outcome of
the stage, and neither that pair nor its weight is sent to the response as a
target.

The request rule is a declared choice. With the retained rule the nodes of
degree one are monitored. Without the degree-one condition every member is
monitored, whatever its degree. A node outside the ring never requests. The
arbitration of several requests is the one of the triangle entry, which is
unchanged. The response monitors the graph's own node objects, so the
names that a caller passes need only be equal to them.

Admission does not read the nodal state. The band, the forms, the labels and
the holders of the maxima belong to the preparation that an evaluation
declares. The
[wiring controls](../tests/operators/test_ring_loss_response_support.py)
replace the batch, the index refresh and the stage by stubs. They fix the
admitted supports, the monitored nodes under each rule and the route of the
requests to one stage, and they execute no operator on a ring. The retained
triangle evaluators are consumed and are not run again. An evaluation that
uses this entry reproduces their recorded outcomes as controls before it
opens a reserved reading, as the
[continuation workflow](../docs/guides/RESEARCH_EVIDENCE.md#continue-from-retained-records)
requires.

<a id="ring-loss-evaluation"></a>
### Evaluation on prepared rings

One evaluation read what executes on the family. This subsection and the
[research program](RESEARCH_PROGRAM.md#research-current-question) declared
it before any batch, operator or stage ran under this law on a ring with
unit winding. The protocol was frozen after an independent review and the
owner's approval, and the frozen evaluator ran once. The declaration
follows as it was frozen, and then the result.

**Law and preparation.** Every call is `run_ring_loss_response` with the
rule without the degree-one condition, so every member is monitored. The
policy is the one of the [declared family](#ring-executed-band), with zero
lag counters, empty histories and one shared kind label. Members
`m0 … m(n−1)` hold phases `2πk/n`, one capacity `u` and stored pressure 0.1.
Forms alternate by a relative ±0.02 around 0.3 on six members and vary by
±0.012 around 0.3 on five and seven. The maxima of capacity and pressure,
both one, sit at one isolated node of phase zero and form −0.3 listed after
the members, or at member `m0`. Every sequence starts from a newly built
graph, which is compared with the declaration before its first call. No
state, counter or cache passes from one sequence to another.

| Arm | Preparation | Sequence | Prediction |
| --- | --- | --- | --- |
| `above` | 6 members, `u = 0.45`, maxima outside | Intact batch, loss of `m0–m5`, one batch | Coherence at every node in both batches. The relation stays absent |
| `below` | 6 members, `u = 0.33`, maxima outside, single-request arbitration | Intact batch | Resonance and a request at all six members. The arbitration abstains and no stage runs |
| `five` | 5 members, `u = 0.39`, maxima outside | Intact batch, loss of `m0–m4`, one batch | Both endpoints request and the stage executes. The pair ends 1.7359 rad apart and no edge is added |
| `edge_high_out` | 6 members, `u = 0.4296`, maxima outside | Intact batch, loss of `m0–m5`, two batches | Coherence at every node in the three batches. The relation stays absent |
| `edge_high_in` | 6 members, `u = 0.4284`, maxima outside | The same | The four steps: the pair is re-created at 0.766359 and every node executes Coherence afterwards |
| `edge_low_out` | 6 members, `u = 0.3646`, maxima outside | The same | The pair is re-created. In the following batch `m1` and `m4` execute Resonance and request, and that stage adds no edge |
| `edge_low_in` | 6 members, `u = 0.3657`, maxima outside | The same | The four steps |
| `outside` | 6 members, `u = 0.397`, maxima outside | For each of the six relations: intact batch, loss, two batches | Resonance and a request at exactly the two endpoints, one stage that adds that pair at 0.766359 and no other edge, then Coherence at every node |
| `inside` | 6 members, `u = 0.397`, maxima at `m0`, no node outside | The same six sequences | The four relations away from `m0` as in `outside`. Each relation of `m0` is answered by its other endpoint alone. That stage executes, scores the pair at 0.700 and adds no edge |
| `second_six` | 6 members, `u = 0.38`, maxima outside, lag limits 8 | Intact batch, loss of `m0–m5`, two batches, the same loss, two batches | The relation is regained at 0.766359. The second stage executes, the pair ends 1.7254 rad apart and no edge is added |
| `second_seven_low` | 7 members, `u = 0.378`, maxima outside, lag limits 8 | The same with `m0–m6` | Regained at 0.801911 and again at 0.763763 |
| `second_seven_high` | 7 members, `u = 0.4`, maxima outside, lag limits 8 | The same | Regained at 0.801911. No member answers the second loss |

The arms run in this order, so that an instrument failure leaves the later
ones unopened. `above` and `five` are the controls of the family and `below`
reads the region under the band. The four edge arms bracket the
[band](#ring-executed-band) of six members, `0.365148 ≤ u < 0.429015`, within
0.00062 on each side of each edge, for the loss of one relation. `outside` is
the reserved arm and `inside` reads
[the second layout of the maxima](#ring-executed-band). The last three arms
read [a second loss](#ring-repeated-loss) with declared lag limits, so that
the selector decides all five batches.

**Controls on the triangle.** Before a ring is prepared, each of the four
arms of the [joint repair record](#acquired-triangle-joint-repair) is rebuilt
at its recorded entry, with every recorded coordinate reproduced exactly, and
run through the triangle entry of the current law. Its status, visits,
requests, link scores, nodal state, lag counters, support and stored index
must equal the retained arm: discrete content exactly and floats within the
tolerance. Operator-step, prior-coherence, inbox, clock and edge-version
bookkeeping are recorded and not compared. The evaluator also records which
archived sources of that record the working tree has changed. A control that
differs stops the evaluation with every ring unprepared. These controls run
for the first time inside the attempt: no retained arm is rebuilt and
executed before it.

**Record.** Each fresh preparation records its nodal state, lag counters,
clock, support and winding reading, and the policies in force: the lag
limits, the grammar mode, the preconditions, the clipping of the form, the
selector cuts, the index weights, the operator factors, the candidate count
and node sample, the link threshold, the policy for a member that stores no
index and the seed. Each call records the request rule and the arbitration
it was given, the index that the selector read and, for every node, its base
choice, its request, the lag counters and limits that the batch consumed and
the executed operator. It records the requests and the status. For a stage
it records the targets, the index and the phases that the stage read, the
candidates, every score and the new edges, or the reason of a rejection. At
return it records the nodal state, the lag counters, the clock, the neighbor
order, the edges and the [winding reading](#ring-winding-reading) of the
declared cycle, which is also read before the call.

**Decision rule.** The [frozen rule](../tests/operators/_ring_loss_rule.py)
compares each call with the prediction of the arithmetic model through six
named gates: index, visits, requests, stage, state and winding. Discrete
content must be equal. Floats must agree within `2e-13`, phases on the
circle. An arm is *as predicted* when every sequence started from the
declared preparation, made every planned call and every gate agrees. It
*deviates* when a named gate differs, when a declared gate of the law stops
a call, or when a sequence has to end early: at a second loss whose relation
is absent, or before a call on a support that the law does not admit, such
as a ring with a chord or with a link to the outside node. The rule derives
that from the support that the last recorded call left. An arm is
*undetermined* when it has no record, when a preparation differs from the
declaration, or when it records any other failure.

The declared gates are a grammar rejection, a precondition rejection, the
phase gate before a Resonance or Coupling dispatch, the identity gate of
Resonance, the two phase gates of the Coupling stage and the law's
postcondition on the stage. A declared gate ends its sequence, and the next
sequence opens from a fresh preparation. A call that differs from its
prediction does not end its sequence otherwise: the later calls are recorded
as measured, on the state that the law left. A failed control, a differing
preparation or any other failure stops the evaluation with the remaining
arms unopened, and the question stays undetermined.

Every predicted decision clears its cut by far more than the tolerance. The
edge arms sit 0.0004 from an index cut by design. Elsewhere the smallest
distances are 0.0025 in the index (`second_six`, last batch), 0.017 in
relative pressure (`second_six`, second answer), and 0.0052 in a link score
and 0.0034 rad at the candidate gate (`second_seven_low`, second stage). The
third batch of a sequence under the default limits runs with the Reception
counter equal to its limit, and forcing needs the counter to exceed it.

**Prior information.** The base choices and the proposal kernel were read on
idealized rings without executing an operator, and the arithmetic model
replays the retained triangle record. The instrument was rehearsed under
this law on rings of five, seven and eight members without phase winding,
which are outside the family: batches of Coherence around a loss, a batch
that the grammar stops, one stage behind a stubbed batch, one batch with
Resonance at two members of low capacity followed by a joint stage, and, on
a ring folded along one arc, calls on a support that a stage repaired and a
second loss of a re-created relation. It also executed the triangle entry on
a triangle state of its own, to compare a rebuilt graph with the live one
that recorded it. No retained arm was rebuilt and executed.

Two corrections came from that rehearsal. In the model, new relations enter
the support in the order of the nodes, which matters only when one stage
adds two edges at a node, and no declared arm predicts that. In the law, a
stage stores its targets as adjacency keys and the following two-phase stage
reads those keys by identity, so equal names held by other objects raised
`KeyError` in a second stage. The law now hands the stage the graph's own
node objects. The same identity reading applies to any graph whose edges
were added through other objects than its node keys, which is a defect of
the stage and is not corrected here.

Other laws have executed on rings with unit winding:
[operator words on one node](../tests/physics/test_phase_winding_certificates.py)
and an all-target Coupling benchmark without functional links. Neither runs
this law, its batch or its request rule. The declared preparations were
built and read, and nothing has executed on them.

**Budget and scope.** Four triangle responses and at most 68 calls of the
law on 22 fresh preparations, with no search over capacities, forms, phases,
orders or seeds and no retry. Agreement shows that the executed path is
consistent with the derivation at these states: the four steps at one
interior capacity for each of the six relations, and both edges of the band
within 0.0012 of relative capacity for one relation. It adds no support for
the supplied batch, request rule, arbitration or selector over alternatives,
and it derives no threshold or weight. A deviation is read at its named
gate. Other pressures and form profiles, the edges of the seven-member band,
the intact floor, the eight-member chord prediction, a member that holds
only the pressure maximum, a second loss at another relation, a ring under
the degree-one rule and any batch that the lag counters force are not
evaluated.

**Result.** The single admitted attempt completed without a technical
failure. The working source differed in 541 engine and test files from the
one archived with the joint repair record, 92 changed and 449 retired. The
four triangle controls still reproduced that record bit for bit, bookkeeping
included. The frozen rule classifies every arm, and the evaluation, as **as
predicted**: 68 calls on 22 fresh preparations agree with the arithmetic
model in every gate. The largest difference is `1.4e-15`, against a
tolerance of `2e-13`. No declared gate stopped a call and no sequence ended
early.

At the reserved state the loss of each of the six relations was followed by
Resonance and a request at exactly its two endpoints, by one joint stage
that re-created that pair at 0.766359 and no other edge, and by Coherence at
every node in the next batch. The winding reading was one before the loss,
undefined while the relation was absent and one again at return, with a U3
margin of 0.1242 rad. At that state the request rule consumed no degree-one
condition.

Both edges of the band lie where the derivation puts them, for the loss of
`m0–m5`. At `u = 0.4284` the endpoints read an index of 0.49953 and
answered. At 0.4296 they read 0.50044 and stayed silent. At `u = 0.3657` the
other neighbors of the endpoints read 0.50042 after the repair and stayed
silent. At 0.3646 they read 0.49958 and answered. That late answer adds no
edge, and it leaves the re-created pair 1.8598 rad apart, beyond the phase
limit: the winding reading stays one with a U3 margin of −0.289 rad. The
relation is then present and no longer phase compatible. Below its lower
edge the band therefore fails by more than a lost silence.

The sampled limits were as predicted, each at its one state. Above the band
no member answered a loss. Below it all six members requested on the intact
ring and the single-request arbitration abstained. Five members executed
the stage and ended 1.7359 rad apart, without an edge. Neither relation of
the member that holds the maxima was regained, at a score of 0.700. A second
loss of the same relation gave an executed stage without an edge on six
members, a second recovery at 0.763763 on seven members at `u = 0.378`, and
no answer on seven members at `u = 0.4`.

This is an executed organization on a support that is not complete, in
which a loss changes the executed choice of its own endpoints and the
supplied rule and stage act on that change, at the declared states. The
supplied premises listed above are unchanged: the batch, its visit order
and clock, the loss, the selector with its graph-wide normalization, the
rule that a form-changing Resonance requests Coupling, the arbitration and
the prepared capacity and pressure hierarchy. The result does not show that
the organization recovers an identity.

The evaluator is consumed. Local evidence is under
`artifacts/ring-loss-response-20261202/`. The protocol has SHA-256
`656c07cd862eb01bc0f273fac9f27f49cfd95a89a88e6e76185aa1839ff0c196`, the
source archive
`410be6064d7d323ce407543099dfac95c9dd52a9a65985554b8477bbfaf0af3d` and the
result XML
`42cfce3cebc3c94345b57ac54c294694d80e8d24bc30147b304af3cea9626581`. The
[reader](../tests/operators/test_ring_loss_response_evidence.py) pins the
three digests, verifies each archived member, requires the working rule and
model to equal their archived bytes and applies the rule to the raw record.
The recorded review is an internal consistency review by a separate agent.
Its first pass required four changes before admission. Its second pass
derived all 68 calls independently and left two inexact statements of the
frozen text on record: the declaration said that every edge arm lies within
0.0006 of its edge, and one lies 0.00062 from it; and the protocol counts
one joint stage in the rehearsal on a triangle state of its own, where two
ran.

The stage defect that the rehearsal exposed was corrected after the
attempt. The runtime layout names each neighbor by the graph's own node
object, and the detached copy of a stage matches adjacency keys as the
graph compares them. A
[control](../tests/operators/test_coupling_jacobi_stage.py) runs two
consecutive stages with targets and edges named by other objects.

<a id="ring-derivation-open"></a>
### What stays open

The band is a reading of source and arithmetic, and the
[evaluation](#ring-loss-evaluation) observed it at twelve states.

- **Evaluation.** One interior capacity for every relation, both edges of
  the six-member band for one relation and one state for each sampled
  limit are evaluated. Other pressures and form profiles, the edges of the
  seven-member band, the intact floor, the eight-member chords and a ring
  under the degree-one rule are not.
- **Factors.** The window and the band use the default factors. The
  triangle preparation did not: it set the Coherence factor to 0.5 and the
  Emission (AL) lag limit to 2. A ring preparation states its own.
- **Paths left out.** A member that holds only the pressure maximum, a
  second loss at another relation, the batches after a stage that leaves the
  pair absent and a batch that the lag counters force all leave the three
  modeled operators.
- **Form of the statement.** The family is the declared set of prepared
  states and the class of losses is one relation between two of its members.
  What holds while the answer is in progress, and for how many batches
  silence is closed, are stated above. Neither trigger identifies a loss. A
  path prepared with the same stored state gives every member the same index
  and degree, so "detects" is relative to the declared family of
  preparations and events. The
  [bibliographic method](BIBLIOGRAPHIC_METHODS.md#bibliographic-ring-loss-response)
  gives these definitions, their sources and their reading limits.

An intact ring has no leaf and receives no request under the degree-one
rule. An open chain has a leaf at each end while intact, so its ends can
request on every batch and it is not a candidate fixed support of that rule.
