# Finite-duration Emission episodes

<a id="emission-episode-status"></a>
## Constitutive status and scope

This chapter specifies an **opt-in constitutive proposal**, not a proof that
ordinary instantaneous Emission (AL) already has a duration. The
[operator-realization criterion](STRUCTURAL_OPERATORS.md#continuous-operator-realization-audit)
permits an explicitly stated revision with its own complete law and comparison
to existing contracts. Ordinary AL, the general runtime and the
[zero-flow native window](NATIVE_OPERATOR_DYNAMICS.md#native-positive-window)
retain their separate behavior.

The existing [AL/IL coordinate limit](NATIVE_OPERATOR_DYNAMICS.md#native-operator-growth-source-boundary)
does not lift its finite-jump histories into continuous evidence. Each finite AL
restarts the continuous history, and activation counts do not converge when the
number of events diverges. Preparing pressure with Dissonance (OZ) likewise does
not derive every subsequent dynamical row. These obstructions motivate an
explicit episode model rather than an implicit reinterpretation of either path.

The [episode executor](../src/tnfr/operators/emission_episode.py) and
[native consumer](../src/tnfr/operators/native_emission_window.py) implement this
proposal. The [API contract](../docs/API_CONTRACTS.md#emission-episode) owns their
admission and failure interfaces. The [research program](RESEARCH_PROGRAM.md#research-current-question)
alone owns the next question; this chapter installs no separate campaign.

<a id="emission-episode-semigroup"></a>
## Primary action and its finite-duration lift

On an admitted unclipped scalar branch, the primary AL map is the translation
`A_b(x)=x+b`, with positive gain b. Whenever all intermediate states remain in
that branch, `A_b(A_c(x))=A_(b+c)(x)`. Choose held capacity nu>0, pressure p>0 and
rate r=nu*p independently of the response. For a supplied duration T>0 define

```text
S_t(x) = x+r*t,        0 <= t <= T,
x_dot = nu*p,         p_dot = nu_dot = theta_dot = 0.
```

Support is fixed and Gamma is absent. Then `S_0` is the identity,
`S_(t+s)=S_t o S_s` on the admitted local domain, and the coordinate endpoint is
the AL map with gain `b=r*T`. Differentiating the explicit expression gives the
stated form row. Conversely, that constant-rate initial-value problem has this
unique form path. This derives the coordinate action for the **chosen** rate;
neither the rate law, pressure persistence nor episode duration follows from the
AL name or translation composition alone.

The units are `[r]=[EPI]/[time]` and `[p]=[EPI]/([nu]*[time])`; the finite AL gain
has EPI units. A supplied schedule sets structural time, not laboratory time.
Initial and prospective final states must remain inside the strict AL latent
and basal-capacity domain and an unprojected scalar branch. Positive monotonic form
then stays in that chart throughout the ideal episode. Negative-rate translation,
clipping, evolving capacity/phase/support, forcing and refreshed pressure are
outside this proposal. Every nonzero form-flow row must belong to an episode
target; a nonparticipant has zero form row, even if its stored pressure is nonzero
at zero capacity.

**The additional lifecycle premise.** One admitted episode counts as one AL
occurrence. Its own grammar is checked before motion; shared activation lineage,
source-glyph provenance and one grammar mark commit at completion. There is no
second AL form jump at that boundary. This convention defines a finite-duration
action and its memory; it is not the limit of infinitely many recorded AL events.
The episode is a synchronous atomic call, without mid-episode operator decisions.
Interrupted/resumable actions would need another execution and memory contract.

Existing public-operator waiting semantics are retained. Episode completion
updates AL grammar/lifecycle, while native `since_AL`/`since_EN` counters remain
owned by native batches. An episode does not silently reset that separate memory.
Thus native decision occasions and waiting inputs remain declared policy.

<a id="emission-episode-numerics"></a>
## Represented execution and observation

The actual canonical integrator supplies the form evolution and its physical
boundary samples. The effective gain is computed **before execution** from
admitted capacity, pressure and duration. The shared AL proposal supplies the
independent endpoint comparator. The bounded implementation rejects an unowned
row, clipping or an endpoint that does not match that proposal, rather than
fitting the gain from the observed change. This is a represented execution
contract; a binary64 pass is not exact real arithmetic on arbitrary inputs.

The episode preserves phase, capacity, pressure and support through the shared
flow contract. Its real `epi_time_history` is retained because the episode has
no instantaneous form jump. Those observed samples can support ordinary native
Mutation (ZHIR); a predicted derivative is never inserted as measured history.
The timestamp of AL lifecycle provenance remains separate from structural time.

Numerical substeps inside one episode do not add grammar or activation counts.
Two separately invoked episodes add two occurrences even if their total duration
and final form agree. Solver derivative/acceleration diagnostics retain their
actual updates: subdivision can change those diagnostics and the most recent
sample interval when separate episodes are used. A selector consuming them can
therefore distinguish executions. No complete-state or selector invariance under
arbitrary temporal refinement is claimed.

For the chosen constant row, the ideal interior rate is r and its interior
acceleration is zero. An initial derivative cache is not evidence of the true
pre-entry rate. Its difference from r therefore does not establish an entry
impulse. The typed observation below distinguishes certified interior quantities,
solver diagnostics and unproved boundary transitions.

<a id="emission-selector-observation"></a>
## Operator-grounded observation for one native decision

For an admitted episode on `(s,t)`, distinguish three channels:

| Channel | Meaning and evidence | Limitation |
| --- | --- | --- |
| Held generator rate r and interior acceleration 0 | Derived from the declared AL episode law and retained complete row | Conditional on held pressure/capacity/support and absent forcing; no boundary-transition theorem |
| Endpoint secant `(x(t)-x(s))/(t-s)` | Exact accounting of represented endpoints from actual execution | Two endpoints do not determine curvature; rounding can separate this secant from the represented generator rate |
| Solver rate and acceleration caches | Actual diagnostics retained at episode completion | Their initialization and numerical subdivision are not observations of the pre-entry derivative |

Two endpoint samples admit infinitely many interpolants. For example, adding
`c*(u-s)*(u-t)` with small c on an interior chart leaves both endpoints fixed
while changing the interior second
derivative by `2*c`. Thus neither the endpoint secant nor its agreement with r
measures zero acceleration. Zero interior acceleration follows instead from
the explicitly selected constant-row law. Its units are `[EPI]/[time]^2`.
Earlier live samples may support a separate temporal-curvature estimate; the
episode-only two-endpoint observation does not erase or reinterpret that history.

The opt-in `emission_interior` selector policy consumes the law-derived channel
for one actual native batch immediately following its own episode. It applies
to the produced complete population, including admitted zero-flow rows. The
ordinary `solver_diagnostic` policy continues to consume stored diagnostics.
The explicit choice is an observation policy, not a uniquely derived law of
operator occurrence or a claim that the episode boundary has zero activity.

One selected channel supplies normalization, the parametric base choice,
hysteresis, score and the soft repetition/force filter. Changing only the base
choice would leave a second acceleration consumer reading incompatible data.
No temporary EPI derivative or acceleration write is needed. The private
producer binds the observation to the actual graph, source, clock and prepared
batch; a detached report cannot activate selection. The native grammar and
each operator's own state admission remain independent requirements.

This distinction has an actual operator consequence in the declared P2 control.
After the same AL episode, one Euler step leaves core cache 2 and two leave 0.
The raw policy requests THOL in the first case and ZHIR in the second. Actual
graph-backed THOL reads active temporal history, not that cache. Its existing
two-sample compatibility result is zero; pressure stays fixed, but its grammar
occurrence pushes OZ outside the core's recent context. The supplementary ZHIR
is excluded by its grammar gate, leaving core phase zero. The second execution performs native
ZHIR, changes phase by 1/4 and consumes its physical interval. Direct native
THOL creates no child in this control.

Supplementary staged ZHIR records its own history-derived acceleration in the
live cache; with these two samples its existing compatibility value is zero.
Direct native ZHIR does not perform that stage diagnostic write. The passive
episode report retains the original completion diagnostics independently of
those later actual actions. This is not measured zero curvature or a selector
overwrite. Pre-response and post-response live caches must be distinguished.

With `emission_interior`, both subdivisions instead request the same admitted
ZHIR/IL pair and retain the same supplementary peer response. The prospective
control compares form, phase, pressure, grammar and consumption while retaining
the differing solver caches. This is scoped decision/action agreement for the same
episode, preparation and policies, not complete-state refinement invariance.
Other durations, policies, boundary histories and operator rows retain their
own obligations. In particular, overlooking a real rate change between two
episodes is not justified by their separate zero interior accelerations.

The [actual THOL continuation](THOL_PRESSURE_FEEDBACK.md#thol-emission-history-continuation)
composes pressure-changing IL/OZ, successive AL episodes, history-derived THOL
and a further AL. It distinguishes signed feedback, successor-domain rejection
and extra episode boundaries from numerical substeps. Its temporal estimate
does not extend the `emission_interior` selection policy to boundary activity.

<a id="emission-native-source-competition"></a>
## Actual native source and competing responses

The new consumer declares this order: complete the AL episode, execute one real
native batch, then consider a supplementary hybrid-growth ZHIR stage. It retains
the episode result and native capture separately, with actual ordered targets,
storage identity, clock and complete endpoint coverage. There is no fabricated
atomic schedule containing the native glyphs. Outside-dispatch form variation
must vanish; cancelling unexplained changes cannot supply operator growth.

For the right-included window (s,t], let F be the observed episode flow increment
and J the sum of terminal native form jumps. Exact represented accounting gives

```text
D = x(t+)-x(s) = F+J,          G = D/(t-s).
```

Captured jump variation is distinct from signed growth. The episode contributes
F once; its effective AL gain is not added again to J. The growth source and
time-basis labels distinguish this proposal from both supplied schedules and
the zero-flow native window. Only the private producer's live graph binding can
authorize a fresh response snapshot; returned reports grant no permission.

An actually completed native ZHIR wins over a supplementary response on its own
target. Other candidates still need their own exact G>xi, active capacity/floor,
live grammar and unused hybrid window. Pressure-normalized selection and supplied
waiting memory are retained, so this is a declared competition policy rather
than an autonomous occurrence theorem.

The consumer requires the existing timestamped native consumption policy.
When a successful supplementary ZHIR leaves valid physical evidence for the
same window and live EPI, it also consumes that identified physical interval
through the shared occurrence owner. An already consumed matching interval
blocks both selection and strict admission. This prevents a later ordinary
native call from reusing those same retained samples. If a terminal native form
jump has invalidated physical history, no physical receipt is invented. The
ordinary level policy and unrelated standalone APIs are unchanged; external
clock/history/ledger rewrites remain outside the intact-memory guarantee.

The episode is atomic. After it completes, a native failure retains the episode
and successful/partial native prefix. The supplementary response has a separate
transaction: its phase, grammar and consumption updates either commit together
or restore the completed post-source graph. No source is replayed or erased to
repair a later response failure.

<a id="emission-episode-discriminator"></a>
## Prospective finite discriminator and remaining questions

The [participation controls](../tests/operators/test_emission_episode.py) use a
unit-weight P2, forms `(1/4,1/4)`, capacities `(8,1)`, phase zero and initial
pressure `(1/8,1/2)`. Actual IL on both (retention 1/2), OZ on both (factor 2),
then IL only on the core give pressure `(1/16,1/2)`. The core has IL/OZ/IL and
zero debt; the peer has IL/OZ and one debt. This asymmetric history is necessary:
an extra peer IL would later push OZ outside the recent-context window.

A duration 1/4 episode has rate 1/2 and effective gain 1/8 on each node, ending at
form 3/8 with one new AL mark. With declared stored Si `(0,1)` and no forced lag,
the core's normalized pressure 1/8 selects native ZHIR and the peer selects IL.
At xi 1/16 the newly observed growth admits the core's actual native action.
The peer's IL restores its debt while retaining a recent OZ, allowing its
supplementary ZHIR. A configured phase increment 1/4 gives each one response;
the core must not receive a second one merely because hybrid growth also crosses.

For a same-interval reuse control, actual IL with zero pressure retention and
zero phase locking on both preserves EPI samples and structural time. Declared
Si zero then makes both ordinary native requests ZHIR. Under consume-and-skip
policy, both must abstain because the shared physical intervals were consumed.
No artificial history or interval is installed for this comparison.

These finite contracts distinguish operator participation, source identity,
response competition and consumption. They do not establish spontaneous episode
timing, a unique pressure law, signed/nonlinear continuous realizations of other
operators, acquired organizations or empirical physics. Generalizing the episode
requires its own complete state, observation and admission argument. The
[independent boundary controls](../tests/operators/test_emission_episode_admission.py)
retain rejected domains and the distinct failure boundaries.

<a id="emission-resonance-request-origin"></a>
## Who requests Resonance after a held Emission?

Consider two aligned NFRs A and B on a single undirected unit edge. The
caller supplies the two Emission (AL) targets and a duration of one unit of
structural time. The [episode-bound native path](../src/tnfr/operators/native_emission_window.py)
completes AL and reads the member states before committing the selected
glyphs in node order. A member can therefore request Resonance (RA) without
the caller naming RA. The [joint RA handoff](NUL_SYNTHESIS.md#reciprocal-resonance-decision-handoff)
has a different causal order. Its caller supplies RA and both targets,
the two-target stage commits, and only then do the members decide whether
to request Dissonance (OZ). That decision cannot initiate the preceding RA.

### A pressure obstruction in the maintained regime

Let `D_i=abs(p_i)/max_j(abs(p_j))` for positive maximum pressure and let
`S_i` be the stored Sense Index actually read by the
[parametric selector](../src/tnfr/dynamics/selectors.py). Use its default
thresholds and weights, with neither a waiting-time override nor a pressure
refresh. Choose the existing `emission_interior` observation. Each member's
rate is constant during this held episode, so its normalized interior
acceleration is zero. With these inputs the base candidate is RA only when
`1/4 < S_i < 1/2` and `D_i < 0.133`. Equality at the pressure cut goes
to Transition (NAV) in this middle interval. The latest own event is the
completed AL, which is ineligible for hysteresis reuse. Neither the score
override nor the configured soft filters can turn another candidate into RA.
Grammar and live admission are still checked when the action is applied.

The [maintained pair](NUL_SYNTHESIS.md#reciprocal-default-gain-switching)
has both pressures in `[3/10,1/2]`. Thus each `D_i >= (3/10)/(1/2) = 3/5`.
This excludes either member requesting RA on this route throughout that
band, even if the observer supplies a different Sense Index. More generally,
for a closed pair with nonzero maximum absolute pressure, a member attaining
that maximum has `D_i=1`. Two simultaneous local RA proposals are therefore
impossible under the same observation and selector premises. The argument
leaves open the possibility of one member initiating a joint action through
a separate mechanism.

### A matched test outside the maintained regime

To obtain independent evidence of eligibility, prepare each case twice.
On one graph run the actual AL-bound selector. On its twin run the same
held AL and then explicitly request one strict two-target RA. Each path
has its own live events and grammar history. The twin tests whether joint
RA could execute at the decision point, before any competing action
changes that state.

Measure the [Sense Index](../src/tnfr/metrics/sense_index.py) from the
two-member graph after the preparatory operators and before AL. Held AL
preserves capacity, pressure, phase and support, so the same measurement
applies at its endpoint. With aligned phases and default weights it is
`S_i = alpha*c_i/max(c) + beta + gamma*(1-D_i)`, where `c_i=nu_f_i`.
The graph supplies both normalization maxima. A member's decision is
attributed to that member within this closed graph; extending it to a
larger graph changes what the observation can depend on.

The in-band control uses a full ordinary round in which both members
decline OZ. Equal capacities and phase alignment give each member
`S_i >= alpha+beta > 0.94`. Both should request Coherence (IL).
The two other preparations start AL with forms `(3/16,3/16)` and
capacities `(1/2,2)`. The same preparatory IL law leaves pressures
`(1/32,1/8)`. In one preparation an additional genuine IL at A halves
its pressure again. Its entry history and its AL form increment therefore
also change. In both cases A's latest event at selection is AL.

| After held AL | Relative pressure at A | Predicted A form | Predicted native requests (A, B) |
| --- | ---: | ---: | --- |
| Ordinary in-band round with equal pressures | 1 | 87/256 | IL, IL |
| Unequal capacities and no extra IL | 1/4 | 13/64 | NAV, IL |
| Same preparation with extra IL at A | 1/8 | 25/128 | RA, IL |

For the last two rows, `S_A=alpha/4+beta+gamma*(1-D_A)` lies between
0.41 and 0.43, and B has `S_B=alpha+beta`. A's score lies between 0.50
and 0.55 in both cases, inside the interval that preserves its base choice.
From `x_i(1)=x_i(0)+c_i*p_i`, B finishes AL at `7/16` in both. Both
members should admit strict joint RA in every twin. Only A should undergo
native RA in the last row. Its read of the sole compatible neighbor can be
checked against the action on A and the separate history on B. It supplies
no evidence of choosing between peers or of B requesting RA.

This tests a distinction identified in the
[bibliographic review](BIBLIOGRAPHIC_METHODS.md#bibliographic-origin-joint-resonance):
grammar determines whether a proposed action can run, while a selection
law and an occasion are needed to determine which action actually runs.
Here the edge, preparations, observation policy, selection rule and time
of the AL endpoint are supplied. The comparison asks which response the
members generate once those conditions hold.

### Observed member actions

The [two controls](../tests/operators/test_reciprocal_ra_request_origin.py)
passed on six separately prepared graphs. All three strict two-target
witnesses completed RA. The three native runs returned the requested
glyphs in the order predicted above. In the ordinary round the two
pressures were `39/128`, both Sense Indices were 0.941700 and both
members chose IL. In the two unequal-capacity cases, A's measured
Sense Index changed from 0.416515 to 0.423802 and its score from
0.511611 to 0.540033. Both remained inside the predicted intervals.

After the extra IL, AL delivered form `(25/128,7/16)`. A's native RA
mixed these two forms equally. The final native forms were
`(81/256,7/16)`; the strict two-target witness ended at
`(81/256,81/256)`. B had already selected IL when A's RA was applied.
The neighbor's form contributed to A's change, whereas B's own history
records AL followed by IL. Available support, a local action using that
support and an action committed on both members have distinct observable
consequences here.

The run retained three advisories: an IL repetition in the extra-IL
preparation and one high incoming pressure warning per member in the
ordinary preparation. All requested actions passed their respective
execution checks. The prospective source, independent review, raw
measurements and verdict are retained locally under
`artifacts/reciprocal-ra-request-origin-20261127/`. The comparison
establishes one state-dependent request at a supplied observation time.
The origin of the initial unequal capacities remains open. The
[peer-response comparison](#native-resonance-peer-response) follows the
effects of that local request into a later action at B.

<a id="native-resonance-peer-response"></a>
## How a peer responds to a member's Resonance

Can B act on a change that A's own Resonance (RA) produced? Two existing
operators give distinct predictions. RA blends A's form with its compatible
neighbor and can amplify A's capacity. Reception (EN) at B can read A's
form through their edge. A [conditional Reception attempt](STRUCTURAL_OPERATORS.md#reception-compatibility-policy)
can also use their relative capacities to decide whether to act at all.
The source of each opportunity must be specified to interpret either effect.

Use six independently prepared copies of the preceding positive case.
They have the same preparatory IL events, aligned phases, unit edge and
held Emission through structural time one. In all copies the first native
batch should select RA on A and Coherence (IL) on B. At the end of AL,
forms are `a=25/128` and `b=7/16`, capacities are `(1/2,2)`, and
pressures are `(1/64,1/8)`. Both intended RA form gains are strictly
positive as required by the [factor contract](../src/tnfr/operators/factor_contracts.py).
The source and receiver comparisons intervene on one gain at a time. They
measure a consequence of varying that output of actual RA; both arms
execute RA. Structural time stays at one throughout the later actions.

### Which form reaches B at its next native action?

Let `g` be the form mixing fraction in RA. Its compatible mean at A is
the single form `b`. Here the amplification trigger passes in both
preparations. With capacity amplification one, the first batch leaves
capacities `(1,2)`, pressures `(1/64,1/16)`, and forms
`(a+g*(b-a), b)`. For `g=1/4` and `g=1/2`, A's forms are respectively
`131/512` and `162/512`. No change in a graph-wide capacity or pressure
maximum distinguishes these two gain settings. Recompute the Sense Index
from each graph. The same phase, capacity and pressure inputs give
the same indices under the two gains.

Supply one more [native batch](../src/tnfr/dynamics/selectors.py). It
advances waiting counters once with zero elapsed structural time. To
separate the origin of B's request from the value it receives, use the
same two initial waiting counts at each gain. With B's initial
`since_EN=2`, its first and second counts are 3 and 4. Only the second
exceeds the configured maximum of 3 and requests EN. With an initial
count of 1 the second count reaches 3, leaving the usual selector to
choose IL. A has no such override and is predicted to choose IL at this
second batch. This direct IL changes pressure and leaves its form intact
before B reads it. The ordinary native EN reads all incoming neighbors.
For this pair its only input is A. At EN mixing fraction `m=1/2`:

| B's second action | B form for RA gain 1/4 | B form for RA gain 1/2 | Difference |
| --- | ---: | ---: | ---: |
| EN when the waiting count reaches four | 355/1024 | 386/1024 | 31/1024 |
| IL while EN is still admissible | 7/16 | 7/16 | 0 |

The predicted EN difference is `m*(1/2-1/4)*(b-a)`. Waiting memory
chooses the glyph in the first row; the neighbor supplies the content
that determines the size of B's form change. IL reads B's pressure and
leaves B's form unchanged under either gain.

### Can A change whether B receives at all?

Fix the RA form gain at `1/2` and change only its capacity amplification
`h` between `1/2` and `1`. Both copies should yield the same
`x_A=81/256` and `x_B=7/16` and complete the same first RA/IL batch.
At a single explicitly supplied attempt on B, use the engine's
[incoming-source policy](../src/tnfr/operators/reception_selection.py)
with aligned phases and maximum relative capacity gap `eta=9/16`.
It checks each incoming source against B's own capacity. The pairwise
denominator happens to equal the graph maximum on this pair. The
implementation reads the two incident capacities directly, independently
of the Sense Index and the selector's global normalization.

Before RA, A's relative capacity gap from B is `3/4`, above the cut.
After RA it is `(3-h)/4` for these gains: A's new capacity is
`(1+h)/2`, while B retains capacity 2. Thus the lower gain gives
`5/8 > eta` and predicts abstention without a new B history entry.
The higher gain gives `1/2 <= eta` and predicts one actual EN on B,
using A's form and ending at `193/512`. Every tolerance in
`[1/2,5/8)` makes the same separation. The common tolerance is an
experimental policy choice. A successful comparison would establish
that the receiver's action can depend on the sender's operator output
at a given opportunity. Each gain remains fixed within a run. In the
higher-gain run the same pair should cross from outside to inside
the compatibility range through RA. The caller still decides when to
examine B.

### Evidence from six prepared pairs

All [three prospective controls](../tests/operators/test_native_resonance_peer_response.py)
passed. In each native form comparison A and B had the same refreshed
Sense Indices across gains, 0.606152 and 0.941700 respectively. B
received exactly half of the 31/512 difference between A's two forms when
its counter reached four. At count three B chose IL in both graphs;
its pressure fell from 1/16 to 1/32 while its EPI stayed at 7/16.
Thus B was active even in the control where its form did not respond.

In the capacity comparison, B had the same form, pressure, capacity,
phase and recorded operator history just before each attempt. Both graphs
offered A as their sole incoming candidate. At A's capacity 3/4 the
source set was empty and B's history ended in IL. At capacity one the
accepted source was A, B's history acquired one EN and its EPI reached
193/512. The source record identified A's form as 81/256. The initial
capacity gap exceeded the tolerance in both runs. Its crossing in the
latter arose during the run at fixed gain.

The run produced six advisory warnings about repeated Coherence. The
reviewed sources, raw observations, warnings and verdict are retained
locally under `artifacts/native-resonance-peer-response-20261127/`.
These results establish a response transmitted across the edge and a
conditional switch in receiver participation, each at a supplied
opportunity. Both initial capacities, the waiting counts where used,
the comparison gains, and the compatibility policy belong to the
preparation. The experiment does not select an event law for when B
should examine a newly compatible source.

<a id="native-reception-crossing"></a>
## Reception on entry into compatibility

A receiver that is compatible now might already have been compatible before
its neighbor acted. The [incoming-source predicate](STRUCTURAL_OPERATORS.md#reception-compatibility-policy)
reads the current incident capacities and phases. Its standalone dispatch
therefore cannot tell those histories apart. The ordinary native Emission
window schedules a member decision batch and an optional Mutation response.
It does not use a change in Reception compatibility to schedule another
event. To investigate that possibility, define an **opt-in occurrence
rule** on a closed pair.

The caller supplies the held AL occasion and the compatibility tolerances.
At an actual local RA, observe whether its source belongs to the other
member's compatible incoming set immediately before and after the dispatch.
Open one EN attempt only for entry from outside to inside. The native batch
finishes first, including the peer's already chosen IL. The rule needs one
completed RA, one completed direct IL, the persisting pair and no competing
supplementary Mutation. Direct IL changes pressure while leaving both
coordinates of the compatibility test intact. Recheck the peer's live
source before committing EN under the ordinary stage grammar and admission.
If the receiver's EN precondition fails, the completed source actions remain
in its history and no EN is recorded. A staged EN advances the receiver's
own operator history. Its native waiting counter retains the value from the
native batch, as it does for the [held AL stage](#emission-episode-status).

This rule uses the NFR that actually resonated to identify its peer on the
existing edge. It adds one possible cause of a receiving *occasion*.
The resulting receiver, incoming form and successful EN are three distinct
pieces of evidence. Reports may retain all three; only the call that
produces the fresh RA can use that occurrence. Inspecting the completed
report adds no events. A later waiting-driven EN has its own cause.

### Prediction with one fixed law

Take aligned positive capacities with ratio `r=c_A/c_B` and capacity
tolerance `eta<1`. Write `q=1-eta`. The pairwise condition
`abs(c_A-c_B) <= eta*max(c_A,c_B)` is equivalent to
`q <= r <= 1/q`. With active amplification `h>0` in RA and constant
receiver capacity the new ratio is `(1+h)*r`. It can enter this interval
only from below. Entry requires `r<q` and
`q <= (1+h)*r <= 1/q`. Equal starting and ending thresholds thus play
different roles: a source starting at the lower threshold already belongs
to the interval, while one reaching it for the first time enters.

Use one unit edge, aligned phases, zero phase tolerance, `eta=11/16`,
`h=1` and RA and EN form mixing fractions both 1/2. Both members start
held AL with EPI 3/16, positive pressures `(1/128,1/16)` left by real IL
and `c_B=4`. Run the same unit-duration held AL, actual Sense Index
measurement before AL and episode-interior selector in every preparation.
At AL completion B has form 7/16. A's relative pressure is 1/8 throughout
this preparation family. Its measured index changes with the initial
capacity. The middle selector band admits RA in the first three rows below;
the last row reaches the upper band and selects IL. B selects IL throughout.

| Initial capacity of A | Native action on A | Relative gap before and after the batch | Predicted extra EN on B |
| ---: | --- | --- | --- |
| 3/4 | RA | 13/16 to 5/8 | One, from A |
| 5/4 | RA | 11/16 to 3/8 | None, already compatible at equality |
| 1/2 | RA | 7/8 to 3/4 | None, still outside |
| 3/2 | IL | 5/8 to 5/8 | None, compatible without a fresh RA |

The first and last rows end with exactly the same capacities `(3/2,4)`
and phases. Observing only current compatibility, even together with those
coordinates, loses whether the crossing happened. An attempt after every RA
would also examine B in rows two and three; checking current compatibility
alone at every boundary would accept rows one, two and four. Only the entry
rule singles out the first. These are different possible occurrence laws.
Admitting the same stages does not derive a unique choice between them.

In the first preparation, A finishes AL at 99/512 and RA at 323/1024.
At structural time one, B's IL halves its pressure and leaves its EPI
at 7/16. A subsequent EN using A as its sole source should take B to
`(7/16+323/1024)/2 = 771/2048`. Exchanging the visitation order should
preserve this form because IL does not change what RA reads here. The
ordinary window on the same preparation should stop with B at 7/16.
In a separate competition control B starts one native decision from
its waiting-driven EN. With A visited first, B should reach the same
771/2048 by an ordinary EN after AL. B's history and retained pressure
distinguish this from an IL followed by an extra crossing-driven EN.
With B's strict Reception ceiling set exactly to its incoming 7/16 in
a separate failure control, EN should reject while the RA/IL batch remains
committed. The experiment supplies the initial pair, capacities, AL clock
and occurrence rule. A self-sustaining sequence of encounters would also
need a mechanism for a compatible pair to leave the range and enter again.

### Observed crossing and the next Emission

The [three controls on eight independent graphs](../tests/operators/test_native_reception_crossing.py)
passed at frozen source. Each of the four initial capacities gave its
predicted native glyph, compatibility history and EN outcome. For the
crossing alone, B recorded IL, AL, IL, EN and finished at 771/2048.
Exchanging the source and receiver roles relative to visit order reproduced
that value on the other member. On the same entering preparation, the
ordinary Emission window left B at 7/16. With native EN already due,
B reached 771/2048 by AL followed by EN, with no extra EN and no IL
pressure reduction in that batch. Endpoint form alone therefore misses
which event sequence occurred. A refusal at the EN ceiling preserved
A's completed RA and B's IL. The source archive, protocol, independent
review and JUnit observations are in
`artifacts/native-reception-crossing-20261127/` locally.

The response also changes what a subsequent held AL can admit. At the
ordinary and crossing successors B has capacity 4 and pressure 1/32.
Its held form rate is 1/8 in both. Starting from 7/16, the strict
endpoint ceiling `x_B<1/2` requires duration `T<1/2`. Starting from
771/2048 it requires `T<253/256`. These are exact consequences of B's
row and ceiling. That first study stopped at structural time one. The
[continuation below](#reception-continuation) checks the other gates.

On the aligned positive chart, repeated RA amplifications of the same
source at fixed receiver capacity increase the ratio `r` monotonically.
IL and EN leave those capacities fixed. These actions alone can enter
the compatibility interval at most once through that mechanism, even
with arbitrarily many supplied decision opportunities. Renewing the
response requires another realized change of relative capacity, phase,
or roles. The opt-in rule supplies the first reception opportunity inside
the engine; formation of the pair and recurrent initiation remain open.

<a id="reception-continuation"></a>

### Continuing from a received form

Use the actual crossing successor above and the ordinary-window control.
Keep the unit edge, positive scalar chart, sources, clock origin, phase zero,
grammar histories and native waiting counters. The two live forms are
`(323/1024,771/2048)` with the extra EN and `(323/1024,7/16)` without it.
Both graphs have capacities `(3/2,4)`, pressures `(1/128,1/32)` and both
native counters at one on both nodes. A held AL and a staged EN have their
own histories. Only a native batch changes these counters. A jump invalidates
the old form samples; the next held flow supplies its own endpoints.

For a supplied duration `T>0`, held AL adds `(3T/256,T/8)`. A's latent
ceiling gives `T<63/4`. B requires `T<253/256` with EN and `T<1/2`
without it. The full interval must also pass grammar, active lineage,
capacity, positive-rate and unprojected-endpoint admission. At `T=3/4`
the first pair should reach `(83/256,963/2048)`. The ordinary preparation's
proposed B endpoint is `17/32`, so the entire held episode should be refused
before the graph clock or either history changes.

The selector consumes **stored** Sense Index. For the main comparison,
measure it from the current graph with `compute_Si` before each new AL.
The caller supplies this observation and the interval. Neither changes
pressure. Held AL has zero interior acceleration and leaves the inputs to
this index fixed. At the first continuation, normalized pressures are
`(1/4,1)`, capacity ratios are `(3/8,1)`, and the refreshed indices are
`(3*alpha/8+beta+3*gamma/4, alpha+beta)`. Both exceed the IL cut 1/2.
The score retains IL and the latest own glyph AL excludes hysteresis.
Both pressures should halve; a further `T=3/4` would give B `1059/2048`,
above its ceiling. In a separate control retain the pre-RA index on both
members. A then has `S=3*alpha/16+beta+7*gamma/8`, pressure ratio 1/4
and score about 0.48. It should select Transition (NAV), giving pressure
`(1/128+3/2)/2=193/256`. B should still select IL. The predicted form
and compatibility are identical at this boundary despite the changed
pressure that the next flow would consume.

To distinguish another EN from a new encounter, use three intervals of
`T=1/4` after each preparation and refresh the index at each boundary.
The second and third native decisions should be IL on both members.
At the fourth, the EN count reaches four, exceeding its maximum of three.
The direct native EN mixes A first and then B with the updated A. Before
this batch the expected forms are `(1313/4096,883/2048)` after the original
crossing and `(1313/4096,63/128)` after the ordinary preparation. The final
pairs should be `(3079/8192,6611/16384)` and `(3329/8192,7361/16384)`.
Both count-driven EN actions occur while the pair is already compatible.

### Why compatibility can persist under the same law

For the prepared pair with fresh readings, every free IL/IL decision scales
both pressures by the same factor. The two waiting counters evolve in step
across the members. Waiting-driven AL and EN change form while preserving
pressure, capacity and phase. Whenever the positive held chart and these
ratios are represented, the same free choice follows. A further constraint
comes from incremental U4b. Supplementary ZHIR needs a recent destabilizer
(OZ, ZHIR or VAL) even if a form jump gives a large growth rate. Neither
initial history contains one, and these admitted actions never insert one.

The compatibility obstruction extends beyond this one pressure ratio.
Consider the same closed unit pair, zero phases, current Sense Index,
positive held rates, default selector settings and grammar in raise mode,
with no recent destabilizer and the same RA amplification factor one.
On the compatible domain `q=min(c_A,c_B)/max(c_A,c_B)>=5/16`, each
member's index satisfies `S>=alpha*5/16+beta>0.419`. With zero
interior acceleration and latest own glyph AL, its score is at least
`alpha*(alpha*5/16+beta)+gamma>0.37`. Thus the low-index and low-score
destabilizing branches are unavailable at any positive pressure ratio.
The free choices are IL, NAV and RA. The high-score override can yield IL;
the default repetition filters leave these three untouched. Lag overrides
add direct AL and EN. U4b continues to exclude supplementary Mutation.

Only RA among these actions can change capacity. For RA the source must
have `S<1/2`, hence `c_source/max(c)<(1/2-beta)/alpha<0.42`. It must
be the smaller member. When amplification fires, its capacity doubles
and stays smaller than its peer's; otherwise it retains its capacity.
RA preserves zero phase on this aligned edge. The other listed actions
preserve both capacities and phases. Consequently `q` cannot decrease
and compatibility is invariant on every admitted prefix of this chart.
An episode refusal can terminate a prefix. This is an operator and
grammar obstruction to a second entry on the declared domain; an
indefinitely viable clock, self-formed pair and dynamics outside the
domain require separate arguments.

### Observed continuation and the origin of the next Reception

All [four prospective controls](../tests/operators/test_native_reception_continuation.py)
passed on five independently prepared pairs. At duration 3/4 the received
pair completed AL and both IL actions. B reached 963/2048. The ordinary
pair refused the same request at time one. Another 3/4 on the received
pair was refused at time 7/4. Both refusals preserved the graph, including
the completed events, structural clock and waiting counters.

With three shorter intervals, both preparations recorded IL/IL, IL/IL,
then EN/EN. At the last boundary the native records attributed both EN
actions to the waiting count and the crossing observer recorded no RA.
The resulting forms agreed with the two predicted pairs above. The
original EN therefore had an observable effect even at the same later
time and with the same subsequent glyphs. On the separate received graph
that retained the older index, A read 0.376393 instead of 0.511333.
It selected NAV and retained pressure 193/256, compared with 1/256
after IL with the fresh reading. The other member still selected IL.
A report of just the two endpoint forms would miss this distinction.
The frozen sources, independent review and individual observations are
retained locally under `artifacts/native-reception-continuation-20261127/`.

There are two distinct requirements for another encounter on this route.
The pair must first leave compatibility. Then a member must request an
admitted RA that brings it back. For example, from the original received
state a capacity-only Silence (SHA) on A with cumulative retention `s`
gives `q=3s/8`. Exit requires `s<5/6`; return by one doubling would
also require `s>=5/12`. The default per-SHA factor `1-1/(4*pi)`
first enters this range on the third application. Even then A retains
normalized pressure 1/4, above the RA request threshold. A separate
IL on A would halve that ratio to 1/8. These calculations identify
independent controls for the [second-encounter comparison](#reception-reentry).

<a id="reception-reentry"></a>

### Isolating capacity and pressure at a second encounter

Start each arm at the actual first Reception on B. At structural time one
A has EPI 323/1024, capacity 3/2 and pressure 1/128. B has EPI 771/2048,
capacity 4 and pressure 1/32. Both phases are zero. Keep the edge and
the two histories, including the first RA and its resulting EN. The
intervention is on A alone. Supply either three successive Silence (SHA)
stages with the default factor, one Coherence (IL), both in that order,
or neither. All are strict pointwise stages at the same structural time.
Read compatibility after each SHA. When present, IL uses the preparation's
zero phase-locking coefficient and halves A's pressure. Both operators
preserve form here. Each SHA also records A's latency and preserves its
form for reactivation. The next Emission must clear that latency and
advance the existing activation lineage. These stages leave the two native
waiting counters at one on both members.

Let `k=1-1/(4*pi)` be the per-SHA retention and `q=c_A/4`. For comparison
with the binary64 engine, start at 3/2 and round *each* capacity product
before multiplying again. The initial ratio and the three subsequent ones
are approximately 0.375000, 0.345158, 0.317692 and 0.292411. Compatibility
includes equality at 5/16. Only the third SHA crosses that boundary.
For A the normalized pressure `D` stays at 1/4 with SHA alone and falls
to 1/8 when A receives the additional IL. The receiver retains `D_B=1`.

Measure the current Sense Index, then supply the same held AL of duration
1/4 to both members. B's endpoint is 835/2048 in every arm. A's is the
represented sum of 323/1024 and `c_A*p_A/4`; it lies between 0.316 and
0.319. Both endpoints stay below the strict ceiling 1/2 and both capacities
exceed the basal floor 1/2. Positive held rates, zero interior acceleration,
grammar, latency and history admission still apply. The selector reads
the held-law acceleration. Rounding the endpoint can make the measured
secant differ slightly from the held rate.

| Supplied to A | Refreshed index of A | Native choices (A, B) | Predicted entry and response |
| --- | ---: | --- | --- |
| Neither | 0.511333 | IL, IL | Remains inside |
| Three SHA | 0.448685 | NAV, IL | Exits at the third SHA and stays outside |
| One IL | 0.518621 | IL, IL | Remains inside |
| Three SHA then one IL | 0.455973 | RA, IL | Exits and re-enters; B receives again |

These indices follow from `S_A=alpha*q+beta+gamma*(1-D)`.
The latest held AL excludes hysteresis. The scores for A in table order
are about 0.584, 0.536, 0.612 and 0.564, all inside the unchanged-choice
band. The middle-index choice is NAV at `D=1/4` and RA at `D=1/8`.
B has high index and selects IL throughout. Both waiting counts reach
two and no recent destabilizer admits supplementary Mutation under U4b.

In the combined arm A can select local RA while outside the capacity
range for B's Reception. RA's own phase check admits their aligned edge.
B's form exceeds the amplification threshold, so A doubles its capacity
and reaches a ratio of about 0.584821. RA mixes A's held endpoint with
835/2048. B completes its native IL before its crossing-driven EN mixes
835/2048 with A's new form. The predicted final forms are approximately
0.362143380 and 0.384929112. Verify the outside-to-inside readings around
this particular RA, the source and target of EN, and the distinct native
and staged histories. A value of B's form alone cannot attribute the event.

The [four-arm test](../tests/operators/test_native_reception_reentry.py)
reproduced all four predictions. With SHA alone, A stayed outside and
selected NAV. With IL alone it stayed inside and selected IL. The
unperturbed control also stayed inside. In the combined arm the engine
recorded both the exit and a fresh RA that doubled A's capacity from
1.169642066 to 2.339284131. B completed IL and received from A a second
time at structural time 5/4. Its form changed from 0.407714844 to
0.384929112. Both native waiting counts remained at two. The log
also recorded a `silence_coherence_antipattern` warning in this arm.
The [pattern catalog](../src/tnfr/operators/grammar_patterns.py) labels
SHA followed by IL non-canonical at severity `error`. The live strict
stage admitted it and the pattern monitor emitted a warning upon
recording the word. These two checks answer different questions.
The four observations are retained in
`artifacts/native-reception-reentry-20261127/`.

### Checking the order of Coherence and Silence

The catalog describes IL followed by SHA as valid with an informational
annotation about possible redundancy. This gives a separate order control
on the same prepared chart. Apply IL to A immediately after its initial
RA, then apply all three SHA to A and supply the same held AL of duration
1/4. The new order gives A the adjacent pairs RA–IL, IL–SHA,
SHA–SHA and SHA–AL. At zero phase and zero phase-locking coefficient,
IL halves pressure while SHA multiplies capacity. Neither changes form,
and their updates on these two coordinates commute even under the
declared sequence of rounded products. The capacity path and first exit
on the third SHA persist. The whole histories are different.

SHA records latency while preserving form. The following real AL should
clear the latency and agree on its endpoint in both orders. At the new
decision, the most recent glyph is AL, the two lag counts are two and
neither history contains a destabilizer. The state-dependent index, base
choice, RA capacity gain and B's resulting EN should therefore again give
final forms 0.362143380 and 0.384929112. Check actual dispatch, histories
and pattern observations in the new order. This predicts equivalence for
these coordinates and this one subsequent window. Both orders use the
incremental grammar. The optional legacy whole-word preference would
exclude consecutive SHA in both.

The [independent order control](../tests/operators/test_native_reception_order.py)
reproduced the same held endpoints, native RA/IL choices, staged EN
from A to B, final forms, pressures, capacities and structural time.
B again recorded two separate
EN actions with an intervening AL and IL. Both the trace and the runtime
monitor recognized RA followed by IL as resonance consolidation and IL
followed by SHA as informational. No warning was recorded in this new
window. The raw record is in `artifacts/native-reception-order-20261127/`.

A second encounter changes the conditions for a third. The new capacity
ratio is 0.584821. At fixed peer capacity, three more default SHA actions
would leave it at 0.456021, still above 5/16. Seven would leave it at
0.327291; an eighth would take it to 0.301246. This calculation concerns
the capacity test alone. A further RA would also need admissible forms,
a suitable pressure ratio and a free decision before a waiting override.
No third encounter was evaluated.

There is already evidence about the origin of a possible next action.
In the [ordinary and received preparations](#reception-continuation), A
has the same form, pressure, capacity, phase, local glyph history and
native counters immediately after its first RA. B's received form differs
from the ordinary branch by 125/2048. A policy reading only those listed
coordinates of A must initially make the same choice in both. Under
three subsequent quarter-duration windows the difference did reach A:
its own waiting-driven EN produced forms 3079/8192 and 3329/8192. That
later form reading is a candidate local signal. Attributing it to B's
earlier reception requires accounting for the peer evolution and the
information actually retained on A.

<a id="local-receipt-identification"></a>

### Can A identify B's crossing-driven Reception?

Fix the crossing-aware window on the same aligned unit edge, with A
visited first, no pressure refresh, the original gains, and one fresh
Sense Index measurement before each supplied AL. The event to identify
is B's **extra EN at the first RA crossing**. B can also receive through
its own waiting rule. Both mechanisms can read the same A and change B
by the same amount. The two mechanisms are distinct labels under a single
law. The earlier ordinary-window control switched the occurrence law.

Distinguish three records at an observation occasion:

- A retains its form, capacity, phase, pressure, grammar state, applicable
  form samples and its own native waiting counts. A stored Si value is a
  supplied graph measurement. Refresh replaces that value.
- At a free selection the [selector](../src/tnfr/dynamics/selectors.py)
  uses normalized pressure `D_A=abs(p_A)/max(abs(p))`, Si and acceleration.
  Here the held AL supplies zero interior acceleration. The selector's
  normalization needs information from both members. A decision trace can
  preserve successive input triples for an analyst. The experiment does
  not install this trace as A's memory. A waiting override chooses its
  operator without evaluating that selector.
- The [crossing dispatcher](../src/tnfr/operators/native_emission_window.py)
  reads the incident capacities and phases around A's RA, observes B's
  actual action and can commit a further EN on B. Its return value
  identifies the cause for the auditor. The operator law supplies no
  return message carrying that label to A.

#### One law, two causes and a delayed observation

Use A's initial `(x,c,p)=(3/16,3/4,1/256)` after preparatory IL, B's
capacity 4, and the following hidden preparations. Counters start at
zero except where shown. Supply one unit of AL and then three quarter-unit
intervals. Counts are initial data, and the comparison makes no claim
about how different counts arise from a common starting history.

| B's preparation | Initial form | Pressure after preparatory IL | Initial EN count | First EN cause predicted |
| --- | ---: | ---: | ---: | --- |
| Crossing | 3/16 | 1/16 | 0 | Crossing after B's IL |
| Waiting, same initial form and pressure | 3/16 | 1/16 | 3 | Native waiting count |
| Waiting, matched successor | 5/16 | 1/32 | 3 | Native waiting count |

B's first AL endpoint is 7/16 in all three. A's is 195/1024. A's RA
mixes the forms to 643/2048 and doubles its capacity. Both kinds of EN
then give B exactly 1539/4096. In the first two preparations all of A's
declared first-window readings agree, including its initial Si and
pressure ratio. The next refreshed free selection can distinguish them.
Its pressure ratio should be 1/8 after B's IL and 1/16 after B's native
EN. In the third preparation it should also be 1/8, although B received
by waiting. The initial ratio in this third preparation was already 1/8.

This gives a scoped positive identification rule. Suppose the crossing of
the capacity boundary is independently known, both stages are admitted,
A's RA preserves its pressure, and B either applies IL followed by EN or
receives by waiting. While B sets the positive pressure maximum on both
readings, `D_after/D_before` is two in the first case and one in the
second, because IL halves B's pressure. This calculation requires both
readings and their order. To test the independent geometry requirement,
give B capacity 5, form 1/8, pressure 1/16 and zero lags. Its first AL
still ends at 7/16. The first RA should leave the capacity ratio at 3/10,
outside the 5/16 cutoff. B's IL should still double A's observed pressure
ratio. At the next window A should request another RA, this time reaching
3/5 and opening B's first crossing-driven EN at time 5/4.

At time 7/4 in the three capacity-four preparations, A's held endpoint
is 2593/8192 and its waiting count selects EN. In the crossing and
matched-successor cases, B should offer 1763/4096, giving A
6119/16384. B should offer 1987/4096 in the same-initial-pressure waiting
case, giving A 6567/16384. Thus even A's later incoming form and own
response can coincide after two different causes. In the matched-successor
comparison the earlier normalized readings distinguish the two histories
if kept. The agreement concerns the specified current record and horizon.

#### A finite-precision ambiguity even with earlier readings

The [incoming-source predicate](../src/tnfr/operators/_reception_compatibility.py)
compares the exact values represented by the two capacities. Si uses a
rounded normalized capacity. To test whether retaining its previous values
always resolves the event, let A have capacity 19/16 and let B's two
capacities be the adjacent binary64 numbers straddling the exact rational
38/5. A's doubling can reach the compatible side only for the lower
capacity. The represented quotients used to compute Si round to 5/32
before RA and 5/16 after RA in both preparations.

Take `p_A=1/256`, `p_B=1/32`, `x_A=3/8` and an initial EN count of two
on A. Choose B's initial form by subtracting its first held increment
from A's first held endpoint. Both nodes should arrive at the same form,
`1555/4096`, so an EN can record a real occurrence while leaving that
form unchanged. Both B preparations select IL. Only the lower capacity
should permit the extra EN at time one. At the next quarter-unit window,
A's own native EN should read the same represented B form in both cases.
Compare A's local forms, capacities, pressures, phases, counts and glyph
histories at both boundaries, its supplied Si and actual free selector
inputs, and the forms entering its operations. Equal observations with
opposite EN labels would exclude an exact decision about that event from
these channels by this horizon. The construction concerns a representable
boundary and includes form-preserving receipts. It does not extend this
obstruction to every real-valued measurement or every nonzero form change.

#### What the motor recorded

All three prospective controls passed on six preparations over eighteen
windows, using one crossing-aware law. In the
[ordinary-capacity comparison](../tests/operators/test_local_reception_identification.py),
A's first record coincided under crossing and waiting. Its next free
pressure reading separated these two preparations, and its own EN at
7/4 gave forms differing by 7/256. The third preparation, which also
received by waiting, reproduced the crossing preparation's entire
declared A record from the first refresh after the event through that
later EN. The earlier readings differed. With B's capacity at five,
A's normalized pressure doubled even though B first received one window
later. The pressure change identifies B's IL under the stated premises.
Inferring EN from it also requires the compatibility and dispatch conditions.

In the [adjacent-capacity comparison](../tests/operators/test_reception_observation_precision.py),
B's own first-boundary words were `IL AL IL EN` and `IL AL IL`. Only the
first graph recorded an EN. A's declared records were identical in both
graphs through its next EN at 5/4, including the incoming peer form
0.409326171875 and A's resulting form 0.39564208984375. Thus a decision
using only those readings by that time must give the same answer in two
cases with opposite event labels. The positive receipt preserved B's
form, and the two preparations straddled a binary64 capacity boundary.
The witness leaves open detection at later times or over a restricted
domain requiring a minimum form change. B's different local word
supplies a candidate for receiver-side feedback. Whether any native
decision consumes that distinction is a separate occurrence question.
The protocol, prospective source review, frozen sources and raw observations
are in `artifacts/native-reception-identification-20261127/`.

<a id="receiver-reception-memory"></a>
### Which memory of Reception can change B's next action?

Keep the same closed, aligned unit pair, supplied AL durations, fresh Si,
parametric selector and incremental grammar as in the preceding study.
The three proposed memories have different update laws:

- A returned Reception adds EN to B's grammar even when its EPI stays
  constant. The next held Emission adds AL before the free selector can
  use the last glyph. The older EN may still occur inside the bounded word.
- A change of EPI on EN clears the previous timestamped form samples.
  The [form-history boundary](../src/tnfr/dynamics/_operator_form_history.py)
  preserves them when the form is unchanged. The declared free selection
  takes its acceleration from the held AL interior.
- The [native batch](../src/tnfr/dynamics/selectors.py) advances each
  waiting count once. A native EN resets its own count to zero. An EN
  added by the [crossing stage](../src/tnfr/operators/native_emission_window.py)
  leaves the count at the value reached by B's native IL. This integer
  counts native opportunities and is indexed by B.

The previous same-law records already distinguish these channels. At the
adjacent capacities a form-preserving EN gives B a different word from
IL alone. Both request and apply IL on the next window (A's own EN reads
the same form). In the matched capacity-four crossing and waiting cases,
B applies IL twice, then EN only in the crossing preparation at time 7/4.
The waiting count read at that third continuation is four after the
crossing and three after native EN. A stricter causal control can bring
this distinction forward and vary the count independently of the word.

#### Prospective separation at the next native opportunity

Use A with initial form 3/16, capacity 3/4, pressure 1/256 and zero
waiting counts. B has capacity four and initial AL count zero. Take one
unit of held AL and then one quarter. Choose three preparations:

| B before the first window | Initial EPI | Initial pressure | Initial EN count | EN count after first window | Predicted next request and execution |
| --- | ---: | ---: | ---: | ---: | --- |
| Crossing, longer wait | 3/16 | 1/16 | 2 | 3 | EN at count 4 |
| Crossing, shorter wait | 3/16 | 1/16 | 0 | 1 | IL at count 2 |
| Waiting, matched endpoint | 5/16 | 1/32 | 3 | 0 | IL at count 1 |

At time one, both crossings follow the same B word `IL AL IL EN`;
the native waiting arm has `IL AL EN`. The preparations give the same
two endpoint forms (643/2048, 1539/4096), capacities (3/2, 4),
pressures (1/256, 1/32) and phases (0, 0) after the first window. All
three B receipts change EPI. On the quarter window the held pair reaches
(323/1024, 1667/4096). After incrementing B's count the batch first
checks AL expiry, which does not apply here, then tests `since_EN > 3`.
Only the longer-wait crossing should skip B's free selector. A should
choose IL in all three. Its form stays 323/1024. If B takes EN it should
mix its held form halfway towards A's, yielding 2959/8192. A free IL
should preserve B's held form and halve B's pressure. Thus the two
crossings isolate a change in a single prepared count with identical
word and material response through the first receipt. The two free
arms test whether different first words can take the same next action
under a matched material state. Their counters also differ. Comparing
those arms alone would not isolate the word.

#### Observed receiver response

The [three-arm control](../tests/operators/test_receiver_reception_memory.py)
confirmed all three predictions in six windows. In the two crossing
arms, B had the same four-glyph history and empty timestamped form
samples at time one. At 5/4 a count of four forced EN before free
selection. It changed B's form to 2959/8192 and kept its pressure at
1/32. A count of two instead allowed the selector to request IL, leaving
form at 1667/4096 and reducing pressure to 1/64. Grammar admitted both
requests and both dispatches returned. In the waiting arm, the prior
native EN reset its count. On the next window B read one and chose IL
with the same free selection readings and result as the shorter-wait
crossing. Its earlier word was different.

This isolates the count as an active coordinate in the studied response.
The [native counter recurrence](NATIVE_OPERATOR_DYNAMICS.md#native-selector-memory-and-occurrence)
explains when the effect can appear. Write `e` for the initial EN count
and `L` for its limit. A first free IL followed by crossing-driven EN
leaves `e+1`. Provided AL does not take priority, the next batch forces
EN exactly when `e+2 > L`. Since the first batch was free, `e+1 <= L`.
Together these conditions give `e = L-1`. A first native EN by waiting
instead resets the count, so the next batch reads one. The counter can
therefore be near expiry even immediately after B received. It measures
native opportunities on these branches. The input clock and initial
counts remain supplied.
The reviewed protocol, frozen source and JUnit traces are in
`artifacts/receiver-reception-memory-20261127/`.

<a id="received-form-emission"></a>
### Can the received form enable the next Emission under the same law?

On the positive held row, let B's form be `b`, its constant rate
`r=c_B p_B>0`, and its strict Emission (AL) ceiling `H`. For `b<H`
the ideal time to the ceiling is `(H-b)/r`. If Reception (EN) changes
only B's form by a signed amount `d` in this row, the ceiling time shifts
by `-d/r`. A lower received form can therefore admit a longer AL at the
same rate. To pass the complete episode the other member, grammar and
lifecycle must also admit it. The ceiling bounds the offered duration;
it gives no preference among the shorter admissible durations.

#### A matched crossing with fixed receiver capacity

Use the strict, crossing-aware entry point on an aligned unit pair, A
then B. Give both nodes EPI 3/16, pressures (1/256, 1/16) after a
preparatory Coherence (IL), and zero native waiting counts. Hold the
same Euler law, zero Gamma, fresh Si before each AL, unit first duration,
and the half-mixing Resonance (RA) and EN gains of the preceding study.
B's capacity is exactly four in every graph. Change only A's initial
capacity between 5/8 and the immediately smaller binary64 value
`5/8 - 2^-53`. Both ratios start below 5/16. RA doubles A's capacity.
The [compatibility test](../src/tnfr/operators/_reception_compatibility.py)
uses exact represented inputs and includes equality. The higher
preparation reaches 5/16 and the lower misses it by `2^-54` in the ratio.

In the first window A has normalized pressure 1/16 and Si about 0.3563.
B has normalized pressure one and Si above 0.94. The predicted native
choices are RA and IL. Before RA the held forms in both graphs round to
(389/2048, 7/16). The direct capacity perturbation in A's ideal first
increment is `2^-61`, too small to change that represented endpoint.
RA then gives the same A form 1285/4096. B's IL leaves its EPI at 7/16
and halves its pressure to 1/32 in both graphs. Only the crossing should
give B the additional EN, which mixes 7/16 with A's form to give
3077/8192. Both native waiting counts should reach one on both nodes.

After this event the direct difference in B's rate due to A's capacity
is **zero**: the two B rows both have `r=4/32=1/8`. Their distinct forms
give ideal ceiling times 1019/1024 with EN and 1/2 without it, a separation
of 507/1024. In A's own row the post-RA ideal rate difference is
`2^-60`; at duration 3/4 its contribution to A's increment is only
`3 * 2^-62` before rounding. A's endpoint remains below 1/2 in both.
For represented operation we test specific durations with a strict margin.

| First preparation | Next duration | Projected B endpoint | Predicted complete window |
| --- | ---: | ---: | --- |
| At crossing | 3/4 | 3845/8192 | AL completes, then RA on A and IL on B; already compatible |
| Below crossing | 3/4 | 17/32 | B fails strict AL admission; pair stays at time one |
| Below crossing, independent short control | 1/4 | 15/32 | AL completes, then RA on A and IL on B; this RA opens B's first EN |

The [held AL admission](../src/tnfr/operators/emission_episode.py) checks
the prospective endpoints before committing flow or recording an AL.
Verify the refusal against B's actual exception and compare the full
graph checkpoint before and after the offer, following the common Si
refresh. For both successful offers require the actual held endpoints,
returned native dispatches and their counter and grammar effects. At
the refreshed selection A has relative pressure 1/8 and Si about 0.4712;
both members should select freely. For the long received pair the final
forms should be (6445/16384, 3845/8192). For the shorter control A's
second RA should move the previously incompatible source inside the range,
giving final forms (1605/4096, 3525/8192). This short control tests whether
the unreceived state still has an admissible continuation under the same law.

#### Observed admission and the next timing question

The [three-pair control](../tests/operators/test_received_form_emission.py)
reproduced the six offers above. Five completed. For the long offer
after EN, B ended its held AL at 3845/8192, with 251/8192 of room
below the ceiling. Without EN the same offer projected 17/32, exceeding
the ceiling by 1/32. The motor refused before advancing either member.
The graph, node and edge state, including the structural clock and
operator histories, matched the checkpoint taken after the Si refresh.
In the short control B reached 15/32 at AL completion, then received
for the first time. Its final EPI after EN was 3525/8192.

The measured difference is fully accounted for in B's admission row by
the downward form change of 507/8192. Neither B's rate nor its native
waiting counts differed at the long offer. The strict ceiling constrains
how far the pair may continue in a single episode. The protocol, reviewed
sources, log and recorded observations are in
`artifacts/received-form-emission-20261127/`.

This preparation also identifies a candidate time **inside** the permitted
interval. Starting from the received state, if B continues its held row,
it regains its pre-EN form of 7/16 after `(507/8192)/(1/8) = 507/1024`
units of structural time. This follows from the end states and the rate.
The long offer passed that level in a single episode. No native decision
was observed there. Whether a member can identify this return from what
it retains, and whether an operator law consumes it, are timing questions.

<a id="reception-return-observation"></a>
### Who can identify the return to the pre-Reception form?

Let `b` be B's EPI immediately before Reception (EN), `u` the incoming
form of A after Resonance (RA), and `y` B's committed EPI. On the
unclipped real half-mixing row, `y=(b+u)/2`. During an already active
held Emission (AL) with constant positive rate `r=c_B p_B`, B has form
`y+r s` at elapsed time `s`. When `b>y` the unique ideal return occurs
at `s=(b-y)/r`, provided the whole interval is admitted. Equality at entry
gives zero delay; for `b<y` this increasing row cannot return. In the
received preparation above, `r=1/8`, `b=7/16`, and `s=507/1024`.
Its absolute structural time is 1531/1024.

**Reads at the event.** The [EN stage](../src/tnfr/operators/network_stage.py)
reads both `b` and `u` before writing `y`. Its stage report records all
three. B retains `y`, capacity, pressure, phase and grammar. The
[crossing entry point](../src/tnfr/operators/native_emission_window.py)
disables source tracking and the [form-history update](../src/tnfr/dynamics/_operator_form_history.py)
clears B's timestamped samples when EN moves its form. Emission lineage
records origin and activation count. Si uses capacity, phase and pressure.
The optional global operator metrics can report the EN change, but are
disabled in this preparation. Its node has no initialized legacy EPI series.
Keeping the stage report or adding a register for `b` would supply a
reference to a future rule. The current B selection does neither.

**Reconstruction.** If both port forms are available at the EN boundary
and the real half-mix is exact, the pair can recover `b=2y-u`. While
the same uninterrupted held rows persist, a joint observer with the
elapsed time can also recover the entry forms by subtracting each
member's own rate times that time. A single B form and its rate are
insufficient when the incoming form can vary. Even the pair's two
committed binary64 forms can lose the old reference through rounding.

#### Three references and one decision time

Use the preceding crossing preparation with A capacity 5/8, B capacity
4, aligned unit edge, identical pressures, grammar, selector and initial
native counts. Vary only the initial forms. For each pair offer one unit
of AL and then the **same** interval 507/1024. Read the first three EN
values from the actual dispatch. Independently compare B's coordinates,
own available history, diagnostics, counts and next native decision. The
ideal return times below start at EN and use the represented committed `y`.

| Initial forms (A, B) | Old B form `b` | Incoming A form `u` | New B form `y` | Ideal return delay |
| --- | ---: | ---: | ---: | ---: |
| (3/16, 3/16) | 7/16 | 1285/4096 | 3077/8192 | 507/1024 |
| (9/64, 13/64) | 29/64 | 1221/4096 | 3077/8192 | 635/1024 |
| (3/16, 3/16 + 2^-54) | 7/16 + 2^-54 | 1285/4096 | 3077/8192 | 507/1024 + 2^-51 |

For the second pair, raising B's initial form by `d=1/64` and lowering
A's by `3d` preserves the compound real output `y=(a+3b)/4`, where
`a` is the held A endpoint before RA. It lowers `u=(a+b)/2` by `d`.
For the third pair, the first AL preserves the one-unit change in the
last place of `b`. At each of the two [binary64 blends](../src/tnfr/operators/_neighbor_epi_kernel.py)
the exact sum falls halfway above the corresponding reference result.
Round-to-nearest, ties-to-even gives the original `u` and `y` both
times. Inverting these two outputs would give the wrong old B form
in the third pair. The unchanged rate and decision counts cannot
resolve that ambiguity.

At the second offered endpoint, the held form of B should be exactly
7/16 in every pair. Only the first hits its own pre-EN level. All three
should nevertheless request and apply RA on A and IL on B at this
endpoint, while remaining compatible. The comparison tests two distinct
causes for a decision at a return time. The native window completes its
[one event-free held interval](../src/tnfr/operators/emission_episode.py)
before invoking the selector. The earlier 3/4 offer traversed the ideal
return time with one Euler step and a later native decision. Supplying
the shorter duration can make those times coincide. Equality of rounded
EPI values at a sample need not identify the first ideal hitting time.

#### What B retained and when it acted

The [prospective three-pair control](../tests/operators/test_reception_return_observation.py)
passed all six windows. At the first EN the actual stage recorded three
different old B forms. The retained B projection matched across all
three after EN and again after the next native decision. It included the
two solver diagnostics, Si, grammar, activation count, waiting counts and
own timestamped samples. The samples were empty just after EN. After
the next window they contained the common post-EN start and the final
7/16. The two pairs in the rounding comparison also had the very same
two port forms after EN. For this declared projection even an exact test
on the current stored values must give the same answer in cases with
different return labels.

At the offered endpoint only the reference pair had recovered B's old
form. B requested and executed IL in all three pairs. Together with the
longer window and the event-free schedule this identifies the source of
the decision time: the caller ended AL there. The receiver had access to
the missing level at EN itself. A future rule can therefore use the actual
pre-EN read as a local reference, provided it specifies its lifetime and
how reaching it creates an occasion. The proof, test, independent source
review and raw records are in `artifacts/reception-return-observation-20261127/`.

The numerical convention matters for such a rule. For the reference
preparation, at elapsed `507/1024 - 2^-52` the ideal EPI is
`7/16 - 2^-55`. This is halfway between adjacent binary64 forms, so
rounding to nearest gives 7/16 already. This arithmetic example was
not an additional offered window. A timing law must specify whether it
targets intersection of the held row or equality of a rounded sample.

<a id="reception-return-timing"></a>
### Can Reception time one further decision?

Consider an EN that actually lowered the receiver's form at structural
time `s`. Its own stage read the old form `b` before committing `y<b`.
Keep that read through this call only. The proposed occurrence law
opens one further AL window ending when the positive held row of that
receiver first returns to `b`. The caller initiates the first AL,
sets its duration and opts into this law. EN supplies the reference,
the post-EN row supplies the rate, and the policy initiates the second
AL. The ordinary native selector still chooses each endpoint glyph.

For each port let `x_i` be its post-EN form, `r_i` the represented
capacity-times-pressure product consumed by held AL, and `H_i` its
admitted upper form bound. With both rates positive, the real affine
rows give a unique candidate measured from EN,

```text
tau = (b - y) / r_B
0 < tau < min_i (H_i - x_i) / r_i .
```

The strict inequality keeps both endpoints inside the open chart and
the linear segments inside when their starts are admitted. The normal
AL checks still apply. Compute the quotient from the represented inputs
as an exact rational. Require both `tau` and `s+tau` to be exactly
representable on the binary64 clock, and verify the receiver's actual
AL endpoint against `b`. This dates the intersection of the affine row.
Rounded equality can already hold at an earlier sample. A positive rate
is essential for this downward case. A change in either the handoff or
the row during the decision preparation invalidates that prediction.

The [three preparations above](#reception-return-observation) predict
distinct delays, even though every receiver leaves EN with the same
form and rate. Compare each with an independently supplied second AL
of exactly its predicted length. Two controls vary how the candidate
return is represented. With initial B pressure
3/64 the post-EN rate is 3/32 and the delay is 379/768. Starting the
reference pair at time 2^49 preserves its first unit step but loses
the exact absolute return time. A third control retains just 1/256 of
B's pressure during IL. The return takes 507/8 and would carry A to
5105/8192, beyond its 1/2 ceiling. In all three cases the prediction
cannot authorize a completed second window. Also test missing and
form-preserving EN, and deliberate changes of receiver form or
pressure during the second decision preparation. Those last two
interventions test rollback. They are not spontaneous disturbances.

#### Observed return and scope of the timing law

The [four prospective controls](../tests/operators/test_reception_return_timing.py)
passed on thirteen independent pairs. Nineteen AL windows completed.
All three source-timed windows reached the level read by their own EN.
The measured delays were exactly 507/1024, 635/1024 and
507/1024 + 2^-51. The first and third pairs had identical represented
port forms just after EN. Retaining the actual stage read distinguished
their later clocks by 2^-51. In each matched control, supplying that
duration reproduced the recorded endpoint forms, capacities, pressures,
sample histories, counts, local words and selector observations.
Every second native batch applied RA on A and IL on B. Each source
was already compatible, so none opened a second crossing-driven EN.

The missing crossing and form-preserving EN supplied no return window.
The two clock controls stopped at their first successor. With slow B,
ordinary AL refused A's projected form of 5105/8192 against its 1/2
ceiling. Changing B's form or pressure during the second Si refresh
also preserved the entire post-EN state. The local protocol, source
archive, review and JUnit observations are in
`artifacts/reception-return-timing-20261127/`. Separate
[transaction tests](../tests/operators/test_reception_return_transaction.py)
cover failures on both sides of the first AL commit.

This supplies one endogenous **duration conditional on the chosen return
level**. The caller supplied the first occasion and the policy. Nothing
in these observations singles out full recovery among possible levels.
For example, in the reference preparation the halfway level is 6661/16384
and its ideal delay is 507/2048. Both are exactly representable and both
ports are below their ceilings then. This is an arithmetic comparator,
not a fourth timed run. A native feature distinguishing full recovery
from partial recovery would give the target an independent justification.
A second crossing-driven EN would also require the pair to leave and
re-enter the compatible range. Its [compatibility invariant](#reception-continuation)
precludes that sequence on the tested aligned branch.
