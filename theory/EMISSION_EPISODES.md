# Finite-duration Emission episodes

<a id="emission-episode-status"></a>
## Constitutive status and scope

This chapter specifies an **opt-in constitutive proposal**, not a proof that
ordinary instantaneous Emission (AL) already has a duration. The
[operator-realization criterion](OPERATOR_MECHANISMS.md#continuous-operator-realization-audit)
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

The [episode executor](../src/tnfr/operators/emission_episode.py) accepts
supplied targets and duration. The [native window](../src/tnfr/operators/native_emission_window.py)
can consume its growth at a decision boundary. A distinct [waiting-driven
entry](#native-waiting-emission) computes the last member's duration on an ordered pair by gain matching, under an opt-in rule. The [Dissonance form-floor crossing](nodal/OPERATOR_PULSE_CLOSURE.md#emission-dissonance-floor-crossing)
uses the source's held form row to locate its first decision opportunity.
The [two-emitter comparison](nodal/OPERATOR_PULSE_CLOSURE.md#competing-emission-floor-crossing)
lets both rows determine which emitter receives that opportunity. The
[selected Resonance](nodal/OPERATOR_PULSE_CLOSURE.md#selected-resonance-floor-return)
then reads the winning emitter's phase-compatible neighbor. Swapping which
neighbor was in phase put the winner on opposite sides of the same floor.
From a matched post-RA form and capacity, two different held pressures
then determined whether C made a [second passage](nodal/OPERATOR_PULSE_CLOSURE.md#post-resonance-second-emission-passage)
during a separately supplied AL of fixed duration.
The [API contract](../docs/API_CONTRACTS.md#emission-episode)
specifies admission and failures. The [research program](RESEARCH_PROGRAM.md#research-current-question)
selects the next investigation.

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
`1/4 < S_i < 1/2` and `D_i < 0.133`. Equality at the pressure cut goes to Transition (NAV) in this middle interval of the parametric kernel; the builtin default kernel compares strictly and sends equality to Resonance (RA). The latest own event is the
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
`q <= (1+h)*r <= 1/q`, the closed interval of the [compatibility policy](STRUCTURAL_OPERATORS.md#reception-compatibility-policy). Equal starting and ending thresholds thus play
different roles: a source starting at the lower threshold already belongs
to the interval, while one reaching it for the first time enters.

Use one unit edge, aligned phases, zero phase tolerance, `eta=11/16`,
`h=1` and RA and EN form mixing fractions both 1/2. Transition (NAV) runs with `NAV_RANDOM=False` and `NAV_jitter=0`, and the Mutation threshold is `xi=1`, as the shared test boundary sets them; with the default jitter the Transition values below hold only up to `1/(8*pi)`. Both members start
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

<a id="reception-recovery-levels"></a>
### Can the operators distinguish halfway from full recovery?

Keep the reference pair, its graph, words, visit order A then B, thresholds
and refreshed Sense Index. After EN the forms are `u=1285/4096` on A
and `y=3077/8192` on B. The held AL rates are `r_A=5/1024` and
`r_B=1/8`. Compare two possible endpoints of that same affine row.
Time in the table starts at EN. The subsequent offer is one unit in
both cases, the duration already used to prepare the pair. Neither its
duration nor the strict ceiling `H=1/2` requires the old B form.

| Endpoint | Elapsed time | B form after IL | Net growth of A | B form proposed by the next unit AL | AL admission |
| --- | ---: | ---: | ---: | ---: | --- |
| Halfway | 507/2048 | 6661/16384 | 389/2048 | 7685/16384 | Admitted |
| Full | 507/1024 | 7/16 | 261/2048 | 1/2 | Refused at the ceiling |

**Which decisions read the difference?** At both endpoints the two
members have the same respective Si values, normalized pressures
`(1/8, 1)`, zero held-interior acceleration and waiting counts below the
override. Their words admit the same free choices. The [native selector](../src/tnfr/dynamics/selectors.py)
therefore selects RA on A and IL on B at either endpoint. A meets the
RA form floor in both cases. The source is already compatible before
RA and remains so afterwards. The crossing rule supplies no further EN.
The full clock, form samples and growth observations can still differ.

In fact the [native window](../src/tnfr/operators/native_positive_window.py)
measures growth from the beginning of AL **through** the native batch.
RA averages the two endpoint forms. Thus A finishes at
`(u + r_A t + y + r_B t)/2` and its measured net rate is
`(y-u)/(2t) + (r_A+r_B)/2`. The same initial form difference makes a
larger contribution per unit time in the shorter window. B's IL
preserves its endpoint form, so its net rate is `1/8` at either time.
The [supplementary Mutation decision](../src/tnfr/operators/operator_growth_mutation.py)
compares these rates with the reference threshold `xi=1`. All are below
it. Incremental U4b independently requires a recent destabilizer. The
last three glyphs, RA–AL–RA on A and EN–AL–IL on B, supply none.
Neither member acquires a ZHIR occasion from these different rates.

**Which next action is available?** After RA and IL the held rates
for a new AL would be `5/512` on A and `1/16` on B. A starts below B
and grows more slowly. B therefore reaches the common ceiling first.
Writing `z` for B's form after IL, its ideal limiting duration is
`(H-z)/(1/16)`, equal to 1531/1024 at halfway and 1 at full recovery.
The [AL admission code](../src/tnfr/operators/emission_episode.py) checks
the represented proposal strictly at each member. The unit offer in
the table uses exact binary64 products, sums and clock endpoints.
An offer of 5/4 separates the same states strictly on opposite sides of
the ceiling. For arbitrary offers near an ideal limit, a sum can round
up to the ceiling before the exact affine row reaches it.

This gives a target-independent difference in what the pair can do next.
It does not supply the time at which either endpoint is visited.
For example, in the [other donor preparation](#reception-return-observation)
the unit offer reaches its ceiling at the same B form, 7/16, while
the old form was 29/64. B still has 1/64 to recover there. Equating
the admission boundary with full recovery would misidentify that case.
The [synthetic contracts](../tests/operators/test_reception_recovery_levels.py)
check detached endpoint states and proposed continuations. The halfway
endpoint and the third AL in the table are counterfactuals.

<a id="equal-recovery-clock"></a>
### Can the same recovery time conceal a different next operator?

At structural time `t=1531/1024` the prepared pair has just recovered
to forms `(v,b)=(331495/1048576,7/16)`, before the endpoint actions.
Let `D=b−v=127257/1048576`. Two established rules can read A at this
clock. The [direct Reception (EN)](nodal/OPERATOR_PULSE_CLOSURE.md#direct-reception-at-recovery)
mixes A's form into B immediately. The [native relay](nodal/OPERATOR_PULSE_CLOSURE.md#changed-form-on-compatible-edge)
first executes Resonance (RA) on A and Coherence (IL) on B. RA mixes A
halfway toward B and doubles A's capacity. IL halves B's pressure. The
changed RA triggers a strict EN on B from the still compatible A. The
two rules produce different histories from a common recovery. Each
consumes its occasion at that clock. Neither starts another joint AL.

**Return map on the two routes.** Let `a,y` be the forms following the
last EN, and `r_A,r_B` the resulting held rates. If that EN's own
pre-jump level is used once more, B returns after `h=(b−y)/r_B` and
A then has form `a+r_A h`. For this preparation all endpoints in the
table are exactly representable and below the strict AL ceiling 1/2.

| Route | Post-EN forms A, B | Held rates A, B | Next wait | EPI difference B−A at next recovery |
| --- | --- | --- | --- | --- |
| Direct EN | `v, b−D/2` | `5/1024, 1/8` | `4D` | `251D/256` |
| Native RA, IL, relayed EN | `b−D/2, b−D/4` | `5/512, 1/16` | `4D` | `59D/128` |

The direct read lowers B twice as far and its recovery slope is twice
as large. Hence both clocks and B's recovered EPI coincide. The ratios
in the last column map one cut to the next conditional cut. Iterating
either ratio would also require the same action and rate law to recur.

**Prospective discriminator.** Use two independent copies of the same
strict, aligned unit pair in A,B order. Start from the [first crossing
preparation](../tests/operators/test_reception_return_timing.py), seed 83,
`initial_duration=1`, serial binary64 Euler, phase and capacity tolerances
`(0,11/16)`, measured Sense Index, held pressures and zero forcing.
Generate the authentic histories with the [return entry](../src/tnfr/operators/reception_return.py).
In one choose direct EN at recovery. In the other choose the native
RA/IL batch with changed-form delivery enabled. Take each final EN's
actual receiver and before/after readings and the live receiver rate.
Grant one ordinary [joint Emission window](../src/tnfr/operators/native_emission_window.py)
for the individually calculated duration in each arm. Refresh Si at
entry to that last window and use the existing episode-interior selector.
This last offer tests what the states admit. Its initiation is supplied.

Predict `h=127257/262144`, absolute time `519193/262144`, and B at 7/16
in both. In the direct arm A should arrive at `85499005/268435456`
and freely request RA, with IL on B. The edge already accepts A, so
ordinary crossing logic supplies no EN. In the relayed arm A should
arrive at `51212093/134217728` and both nodes should request IL.
Check the strict dispatches, source, capacities, pressures, native
counts (two versus three) and any EN at that last clock. The different
histories test whether B's form and clock alone predict the next action.
They do not isolate any single earlier operator as its unique cause.

Freeze the [two-arm comparison](../tests/operators/test_recovery_equal_clock.py)
and its sources before execution. Budget two authentic first windows,
two recovery ALs, two further granted ALs, two first and two endpoint
ENs. End each arm at its granted endpoint and stop on a discrepancy.
The finite bound below uses no further windows or parameter sweep.

**Observed response.** Both runs reached exactly the predicted clock and
B form. The direct arm returned RA on A (whose form then became
`202939517/536870912`) and IL on B. The relayed arm returned IL on both.
In the direct arm the edge was already compatible before and after RA.
In the relayed arm there was no RA. Neither ordinary window delivered EN.
The two successful AL episodes establish feasibility of this conditional
next recovery. Their input was an explicit offer computed from the preceding
EN report. The existing return entry retains the reference within its call
and finishes at that EN. In particular, even if the relayed EN had opened
its own next window, the IL/IL result would offer no fresh EN reading to
rearm this mechanism.

**Finite bound after the relay.** Keep the prepared aligned pair, support,
selector, strict grammar, hard bounds, positive held AL rows and ordinary
native windows. Even granting their durations and measuring Si before each
window cannot sustain this mechanism. Here is a bound independent of the
chosen durations on this domain.

1. The capacity ratios to the maximum are `5/8` and one. With default
   weights, aligned phases give each measured Si at least
   `α(5/8)+β>0.65` at every pressure ratio. The free base choice is IL.
   The latest own glyph AL excludes hysteresis, and even the score lower
   bound `α·0.65+γ>0.33` excludes the low-score override at zero
   interior acceleration. Free IL and lag-driven AL or EN preserve
   capacity and aligned phase. The initial words and these actions supply
   no recent destabilizer for supplementary Mutation (U4b). Thus every
   successfully admitted ordinary window stays in this selector domain.
   See the [aligned-pair proof](#reception-continuation) and
   [native selector](../src/tnfr/dynamics/selectors.py).
2. Both native waiting counts start at two on both members. They advance
   only at native batches. If reached, visits 3 through 6 therefore give
   IL/IL, forced EN/EN, IL/IL and forced point AL/AL. Visit 4 resets
   the EN count alone. Visit 6 exceeds the AL maximum of five. Waiting
   counts do not supply the occasions for those visits.
3. Immediately after the relay the smaller EPI is
   `W=790247/2097152>3/8`. Every admitted positive held AL preserves
   this lower bound and IL leaves form unchanged. At visit 4 each
   [half-mixing EN](../src/tnfr/operators/_neighbor_epi_kernel.py) is
   monotone in both inputs and fixes `(W,W)` exactly in binary64, so the
   bound holds through the sequential reads. At visit 6 each point AL
   adds the configured `1/8` to an input below 1/2. The hard upper
   bound of one is inactive. Each output is at least
   `W+1/8=1052391/2097152>1/2`. The next [joint held AL](../src/tnfr/operators/emission_episode.py)
   then fails its strict entry ceiling.

There are at most four additional **completed ordinary windows** after the
relayed EN, including the one granted in the comparison. Admission may
fail earlier. This bound concerns the prepared relay and its configured
operators. It excludes an infinite sequence here independently of how
small its hypothetical waits might be. Visits 4–6 are branches of the
proof, not observations. The prospective overlay and JUnit from the
two-arm study are in `artifacts/equal-recovery-clock-20261129/`, on base
`f24cb5acfd9bc7013fc819adddbdecbebcba2e08`, overlay SHA-256
`8a2527000fdc20642a30bcf2b16ea8cf246c8159110990bc8c8b532e0139791e`.

<a id="waiting-emission-handoff"></a>
### What does a waiting-driven AL actually start?

At a supplied decision occasion, the [native batch](../src/tnfr/dynamics/selectors.py)
increments each member's AL and EN waiting counts. A member with previous
AL count `k` requests AL if `k+1 > AL_MAX_LAG`, ahead of an overdue EN.
The free selector is bypassed for that member. Live grammar still applies.
The batch dispatches the admitted glyphs in node order at the supplied
structural time. Its waiting rule reads a count of visits and returns a
glyph. It neither advances the clock nor returns a duration or a set of
other emitters.

Compare a successful direct return on member A with a positive
[held episode](../src/tnfr/operators/emission_episode.py) that includes A.
Use the unprojected scalar branch with positive gain `b`, positive held
rate `r` and exactly represented updates. The two calls have different
effects on the same member.

| Record on A | Waiting-driven AL at time s | Held AL opened from that successor for T > 0 |
| --- | --- | --- |
| EPI | The direct glyph adds b at s. | Flow adds rT by s+T. Completion adds no further form jump. |
| Grammar and source | Advances one operator step and records AL. | Advances one more step and records AL at completion. |
| Activation lineage | Leaves the activation flag, count and origin as found. | Initializes the count at 1 or increments a retained count. |
| Waiting and form history | Resets the AL count to zero, caps the EN count, and invalidates existing physical form samples if EPI changed. | Preserves the native waiting counts and the samples of its held flow. |

The native batch dispatches the [direct glyph](../src/tnfr/operators/__init__.py).
The public [Emission class](../src/tnfr/operators/emission.py) has a
separate lifecycle. Consequently a retained lineage count of one can
coexist with two AL steps on A. The operator-step index also distinguishes
these steps when a short history buffer discards their letters.

**A two-node check.** In the [synthetic contracts](../tests/operators/test_waiting_emission_handoff.py)
A starts at EPI 1/8, with two previous waits and a limit of two. At
either supplied time, 1 or 8, the third visit yields AL on A and IL on B.
A immediately reaches 1/4. After that batch the held rates are 1/4 on A
and 1/8 on B. An offer to A alone fails because B has a nonzero row
outside the targets. Starting from the same successor, both a quarter-unit
and a half-unit offer to the pair succeed. They take A to 5/16 and 3/8
respectively. In either case A has two new AL steps and its lineage is
initialized only on completion. With an existing count of three, the same two steps
leave four. In the separate ceiling control A starts at 3/8 and the
direct glyph reaches 1/2, where strict held AL refuses entry.

**What a replacement would have to preserve.** Concatenating the two
calls yields `x+b+rT` on A. Realizing the *original* gain through a
hold instead would require choosing before the jump. In the ideal affine
law the only candidate is `T=b/r`. For several requesting members a
common duration requires equal gain-to-rate ratios, and each nonrequester
must have zero form flow if the target set is to stay unchanged.
Representability, strict admission, grammar, lineage and the peer's view
still need separate checks. For example, with a half-mixing EN immediately
after A at the same decision time, B reads A's new form. Delaying A's
jump while keeping that read at s changes B's result by b/2 on the
unclipped branch. The [native order control](../tests/operators/test_native_epi_source_participation.py)
already demonstrates that an EN can see this difference. A duration
inferred by matching the configured gain would preserve an endpoint under
these conditions. The native waiting law itself selects no holding time.

<a id="waiting-emission-replacement"></a>
### Which observations survive replacing the waiting jump with one held AL?

Compare two copies of a unit edge, with A visited before B at time
`s=1`. A is due for AL, starts at EPI `x=1/4`, and has a configured
gain `b=1/8` and a positive held rate `r=1/4`. B starts at `y=1/8`
with zero pressure and zero form flow. Both nodes have zero phase.
The native batch on the first copy commits AL, then B's admitted glyph,
at time 1. On the second copy the comparison explicitly supplies that
same peer glyph at time 1, while A still has its initial form. It then
calls one held AL on A. This places the peer read at the original
occasion without inserting an action inside an atomic episode. Only
the first copy obtains its choices from the native batch.

Matching the point gain under the held law requires `rT=b`, giving a
unique ideal duration of 1/2 on this row. The strict episode chart
admits A throughout, and the final clock 3/2 is exactly representable.
The [two-node controls](../tests/operators/test_waiting_emission_replacement.py)
read the following results at each branch's own endpoint.

| Observable | Immediate AL at 1 | Held AL completed at 3/2 |
| --- | ---: | ---: |
| A's final EPI | 3/8 | 3/8 |
| New AL steps in A's grammar | 1 | 1 |
| A's waiting count `since_AL` | 0 | 2 |
| A's lineage count, initially absent | Absent | 1 |
| B's final EPI if B applies IL at 1 | 1/8 | 1/8 |
| B's final EPI if B applies EN at 1 | 1/4 | 3/16 |

A's grammar state agrees, including its operator-step index. B also
records the same peer glyph on each copy. The point
jump invalidates A's previous timed form sample. The hold retains the
sample at 1 and records its endpoint at 3/2. With a prior lineage count
of three the direct glyph leaves three and the hold records four. The
held comparison never consumes a native visit, which accounts for its
retained waiting count. In the passive-peer case, offer each successor
one more native visit at its own clock. On the direct copy A's count
advances to one and it freely selects IL. On the held copy the count
advances to three and forces another AL. A replacement in the selector
would need its own rule for consuming the original request once.

**Why B can distinguish the two actions.** On this single-neighbour
affine row, EN with mixing fraction `m` writes `(1-m)y + m(x+b)`
after the immediate jump, and `(1-m)y + mx` before any elapsed flow.
The difference is `mb=1/16` for the tested half-mix. Only B's EN
waiting count was changed to turn the passive IL preparation into this
reading preparation. A has the same own state and request in both.
Moving EN to 3/2 in a separate control recovers B's value of 1/4 at a
different time. A's terminal EPI and word therefore give insufficient
information to preserve this interaction at its original time.

**Exact time and rounded gain.** The [numerical controls](../tests/operators/test_waiting_emission_duration.py)
use the engine's represented rate (capacity times pressure). With
`r=3/8` and `x=b=1/8`, the exact gain-matching duration is 1/3.
The two adjacent binary64 times on either side of 1/3 give exact
products `b-2^-57` and `b+2^-56`. Both round to `b` under ties-to-even.
From time zero both offers complete with recorded gain 1/8 and EPI 1/4,
at distinct times. Even an exactly representable duration can fail.
At structural time `2^53` the runtime clock cannot advance by 1/2.
At time zero with `x=3/8`, the same duration at rate 1/4 reaches the
strict form ceiling of 1/2. Both offers are refused before changing the
recorded state. An exact timing claim needs a representable ratio and
absolute endpoint, as well as admission and agreement of the executed
form update. Equality of stored gains alone cannot date an emission.

<a id="waiting-emission-joint-admission"></a>
### Who can admit A's emission at its turn in the pair?

A's own form, capacity, pressure and grammar can establish some of its
entry conditions. Given its waiting count, the configured lag limit and
gain, A can be due for AL and have an exact candidate duration `b/r_A`.
Two independent questions still concern B. Would B's form evolve during
an episode on A alone? Which action, if any, will B actually take at the
decision time? A's waiting rule reads neither fact.

| Moment in the [native batch](../src/tnfr/dynamics/selectors.py) | Information and effects |
| --- | --- |
| Before selecting | Preflight records the graph's visit order, validates the input counters and computes their successors. After selector preparation the batch readmits its inputs and advances the waiting counters for every member. |
| After selecting, before the first dispatch | Both requests and their order are known. The batch readmits live context. Each member's operator gates and grammar still run at its own turn. |
| A first, B second | Before A's jump, B's eventual admission and read are pending. Once they are observed, A has already dispatched on a successful path. |
| B first, A last | After B returns and A's grammar accepts AL, the batch knows B's actual action and its position relative to A. This is the first point with that evidence and A's accepted request while A's jump is still pending. |

The [held episode](../src/tnfr/operators/emission_episode.py) owns a
separate graph-wide admission. For target set `{A}` it requires positive
represented rate on A and either zero capacity or zero pressure on B.
It also checks the clock, grammar, strict form chart and lifecycle on its
entry state. The ordinary native batch sends a waiting AL to its point
operator. The [opt-in pair entry](#native-waiting-emission) can instead
admit the held episode at A's turn. A passive decision trace records the
outcome of the chosen entry.

**Why current information about B matters.** With A fixed, changing
B's pressure from zero to a positive value at positive capacity changes
whether A alone covers the moving forms. Changing B's EN waiting count
can instead change which glyph B requests with the same pressure.
All four combinations occur with the same A record. Even with zero
pressure and the same EN request, B at zero EPI receives with the
prepared prior word, while an empty word makes U1a refuse EN as its
first glyph. Thus A's own inputs cannot determine the joint answer, even
when one gives A the clock, gain and lag limit common to these pairs.
[Joint information controls](../tests/operators/test_waiting_emission_joint_information.py).

Coverage at selection can also become stale. On the unit pair let
B have capacity 1 and pressure 1/4. A genuine IL on B with retention
zero brings its pressure to zero. With retention 1/2 it leaves 1/8.
Only the first successor removes the uncovered flow row. One copy
supplies IL on B so the episode preflight can examine the resulting
state before A acts. In another copy the native batch actually chooses
and applies IL on B first, then AL on A. B's resulting pressure and
form match the isolated check. The retention factor is configured.
The enabled hold itself was checked for admission at that boundary.

**Who consumes the wait?** The batch advances every member's counters
once per admitted visit. A returned direct AL resets its own AL count
and caps its EN count after the normal post-dispatch bookkeeping. A
request alone cannot do that. The [ownership controls](../tests/operators/test_waiting_emission_batch_ownership.py)
start A at counts `(since_AL, since_EN)=(2,3)`, with limits `(2,3)`.
B is due for EN. The batch is called at time 1.

| Visit order and outcome | A's counts afterwards | B's form and EN outcome |
| --- | --- | --- |
| B then A, both return | (0, 3) | 3/16, EN committed |
| B then A, grammar refuses A's AL | (3, 4) | 3/16, EN committed |
| B then A, AL passes grammar but its projected form would decrease | (3, 4) | 0, EN committed |
| A then B, grammar refuses A's AL | (3, 4) | 1/8, EN requested but never checked or dispatched |

The grammar-refusal preparation gives A a legacy word with U2 debt of
three. The projection control starts A and B at opposite represented
forms, -0.99 and +0.99. Their half-mix gives B exactly zero. A's gain
of 0.001 is positive, but soft projection would lower A's EPI. Its
dispatch therefore refuses before the form write. In the last row
even B's counts advance, to (1, 4).
These are specific failure boundaries. A failure after an operator has
written state requires checking that actual boundary.

A separately called held AL owns a transaction starting at episode
entry. In the ceiling control A starts at 3/8 and would reach the
excluded 1/2. Refusal leaves B at 1/8 if offered before B acts, and at
1/4 if offered after a separately supplied EN. The latter call starts
with B's action already in the state. Neither offer touches the native
wait. Thus the existing batch owns the visit and the reset, and the
episode can restore only its own work. A last-position realization could
use the actual state left by B to check the episode before A jumps. It
would still have to bind one successful completion to one native reset.

<a id="native-waiting-emission"></a>
### One waiting request, one held Emission

The [opt-in entry](../docs/contracts/OPERATOR_EVENTS.md#a-native-waiting-emission-on-the-last-member-of-a-pair)
lets B finish its ordinary turn at time `s`. A's waiting request and live
grammar admission then open the duration check. On this closed pair the
held row gives `r_A = nu_f_A * delta_nfr_A > 0`. For the configured AL gain
`b > 0`, matching the point action requires `T = b/r_A`. Both `T` and
`s+T` must be exact binary64 values. B must have a stationary form row
after its action. A must remain in the strict latent chart through completion.

The [paired controls](../tests/operators/test_native_waiting_emission.py)
start with `s=1`, A at EPI 1/4, rate 1/4 and gain 1/8. B's Reception (EN)
reads A at time 1 and leaves B at 3/16. In a second preparation B's
Coherence (IL) removes its pressure and leaves B at 1/8. In both cases
A reaches 3/8 at time 3/2, records one AL and adds one activation to
its lineage. Its waiting counts finish at (0, 3). The ordinary point
batch gives the same forms, words and counts at time 1. The held path
also retains A's two physical samples at 1 and 3/2.

When both members are already due on their first visit, B performs its own
point AL. In that control B reaches 1/4 before A starts. Both members add
one AL to their words, and only A gains a counted activation. Thus the
single held occurrence is local to A.

Exact gain matching refers to `r_A*T=b`. The model stores the result of
adding this gain to EPI in binary64. With A at 1/4 and `b=r_A=2^-56`,
the exact duration is 1 and both the point and held endpoints round to
1/4. The activation can therefore count even with zero stored form change.

A surviving peer pressure, a latent-ceiling hit, an inexact duration such
as 1/3 and an inexact absolute endpoint each refuse the terminal hold.
A refusal after B returns keeps B's word and A's incremented counts
(3, 4). A monitor that changes the waiting memory at completion triggers
the same rollback even after reaching the proposed endpoint. The
original count dictionaries remain attached. A second offered visit after
success checks a fresh request. This establishes how a visit can time one
activation. What causes the next visit is a separate question.
In the [Resonance-linked pair](nodal/OPERATOR_PULSE_CLOSURE.md#resonance-waiting-emission),
a fresh RA opens one visit under an explicit rule. Two different RA
endpoints allow the same waiting request while only one admits the
whole gain below the latent ceiling.

<a id="waiting-emission-next-visit"></a>
### Does the completed Emission initiate a decision?

**Comparison fixed before the checks.** Start from the two B-then-A
preparations above. Use the builtin default selector, the strict grammar,
the same unit edge and the same Euler step as in the
[waiting Emission controls](../tests/operators/test_native_waiting_emission.py).
Keep the completed pair at time 3/2 and offer a copy one ordinary native
visit at that same time. A second control on the IL preparation supplies
only a further 1/4 of held flow, with an empty operator word. Each branch
ends at its return, with no pressure refresh or additional call.

A's two EPI samples predict a signed rate of 1/4 above the configured
Mutation (ZHIR) threshold of 1/8. A's EN count ends at its limit of 3.
One native visit should increment it to 4 and request Reception (EN)
before a free selection on A. With B stationary at 1/8 after IL, half
mixing should give A an EPI of 1/4. With B at 3/16 after EN, it should
give A 9/32 if B abstains. The flow-only control instead predicts an
endpoint at 7/4 with A at 7/16 and B at 1/8, the same words, counts and
lineage, and a fresh signed secant of 1/4 on the new interval. A native
request launched by AL itself would have to appear before any further
offered visit.

**Observed at the same starting endpoint.** The [continuation controls](../tests/operators/test_waiting_emission_next_visit.py)
copy the actual completed graph, including its waiting counts, words and
lineage. A has EPI 3/8 and one counted activation in every initial copy.
The two-sample interval from 1 to 3/2 is fresh. Its signed rate and A's
capacity pass the runtime checks for ZHIR. A separate read-only grammar
check rejects that candidate under U4b: A's word `AL, IL, AL` has no
recent destabilizer. These reads preserve the observed forms, words,
waiting counts, lineage and clock.

| Operation supplied after AL | B on the additional visit | A's next action | Final clock | Final EPI of A |
| --- | --- | --- | --- | --- |
| Return at the endpoint, either preparation | No visit | None | 3/2 | 3/8 |
| One ordinary visit, B previously executed IL | Selects and executes IL | EN due by waiting | 3/2 | 1/4 |
| One ordinary visit, B previously executed EN | Requests ZHIR and abstains at signed rate zero | EN due by waiting | 3/2 | 9/32 |
| Empty-word flow for 1/4, B previously executed IL | No visit | None | 7/4 | 7/16 |

On either offered visit, A's counts advance from (0, 3) to (1, 4).
The due EN bypasses A's free selector. Its change of
form clears A's timed samples, leaves the ZHIR consumption ledger empty
and resets the counts to (1, 0). When B requests ZHIR, its own samples
give the zero rate behind its abstention. In the flow-only
branch both words, both sets of counts and A's activation lineage stay
fixed. A now has a new usable interval from 3/2 to 7/4 at the same rate.

**Where a visit comes from.** The [waiting entry](../src/tnfr/operators/waiting_emission.py)
consumes A's wait and returns. The [episode](../src/tnfr/operators/emission_episode.py)
integrates its declared interval, commits AL's lifecycle and records its
word. The [event executor](../src/tnfr/operators/event_runtime.py) has
no further scheduled glyph in that interval. The next native decision
requires a call to the [batch](../src/tnfr/dynamics/selectors.py) or a
[runtime step](../src/tnfr/dynamics/runtime.py) configured to apply glyphs.
The separate [Emission-window entry](../src/tnfr/operators/native_emission_window.py)
explicitly calls a batch after its episode. This identifies the caller in
these synchronous paths with builtin selection and no dispatching callbacks.
The held endpoint supplies evidence a later decision can use. It supplies
no invocation of that decision.

<a id="waiting-emission-peer-pressure"></a>
### Can a peer with stationary form change A's next operator?

A previous [two-target episode](#emission-episode-discriminator) used a
supplied duration and two growing forms. Here only A's row moves during
the held AL. B must have zero pressure to keep its form stationary at
positive capacity. At zero capacity its stored pressure can instead
vary between preparations while its held form rate stays zero.

**Bounded comparison fixed before evaluation.** Use the same closed
B-then-A unit pair, builtin default selector, binary64 Euler integrator,
strict grammar in raise mode, seed 43, no pressure refresh and one worker.
At time 1, set A's EPI to 1/4, capacity to 1, pressure to 1/4, phase and
stored Si to zero, and supply its prior word `AL, IL, OZ, IL`. B starts
at EPI 1/8, zero phase and capacity, Si 1 and word `AL, IL`. Only B's
initial signed pressure differs between the two copies. Counts
`(since_AL, since_EN)` start at (2, 0) on A and (0, 3) on B, with limits
(2, 3). Use the existing IL strict `event_domain` profile on both copies.
The default strict capacity test for IL would reject B at zero capacity.
Check that distinction separately. Fix EN half mixing, IL half pressure
retention, deterministic OZ with factor 2 and a ZHIR phase increment of
1/4 radian. Mutation requires signed rate above 1/8 and an unused
timestamped interval. The initial histories and waiting counts are supplied.

The horizon is one waiting Emission entry and one ordinary native visit
at its endpoint per copy. The first entry should give a point EN on B
(1/8 to 3/16), then one held AL on A (1/4 to 3/8 between times 1 and 3/2).
A's counts should be (0, 1) and its activation count 1. On the next
visit B should choose IL in both arms. The selector prepares A's inputs
before that IL halves B's pressure. At initial pressure -1, expect OZ
to double A's pressure, preserve its phase, and leave the interval
unconsumed. At -2, expect ZHIR to rotate A's phase by 1/4 and consume
the interval (1, 3/2) once. Both forms and the clock should stay fixed
during the second visit. Compare the actual requests, strict grammar
decisions, returned actions, physical samples and consumption ledgers.

**What the selector reads.** With A's Si zero and both counters below
their forcing limits on this visit, the [default selector](../src/tnfr/dynamics/selectors.py)
compares `D_A = abs(p_A) / max(abs(p_A), abs(p_B))` with 0.133. It
proposes OZ above the cut and ZHIR at or below it. Here the denominator
is positive and the quotients 1/4 and 1/8 are exactly representable.
The [normalization](../src/tnfr/metrics/common.py) reads stored pressure
over all nodes at preparation. B's first EN uses the edge to read A's
form. A's subsequent pressure comparison uses the population maximum.

**Observed.** In the [paired controls](../tests/operators/test_waiting_emission_peer_pressure.py),
B's prefix EN changed its EPI from 1/8 to 3/16 in both copies. It stayed
at 3/16 throughout the held AL and the next visit. At that visit A had
EPI 3/8, one activation, word `AL, IL, OZ, IL, AL` and the same unused
interval with signed rate 1/4. Both OZ and ZHIR passed the grammar and
their separate strict operator checks in each preparation. The actual
native selector, grammar and direct dispatch then produced the following
outcomes at time 3/2.

| B pressure at preparation | A's normalized pressure | B pressure after IL | A's returned glyph | Final A pressure | Final A phase (rad) | A's AL interval |
| --- | --- | --- | --- | --- | --- | --- |
| -1 | 1/4 | -1/2 | Dissonance (OZ) | 1/2 | 0 | Unconsumed |
| -2 | 1/8 | -1 | Mutation (ZHIR) | 1/4 | 1/4 | Consumed once |

In the second copy, recalculating the ratio after B's IL and before A's
action would give 1/4 and predict OZ. A actually returned ZHIR using
the prepared 1/8. The forms, clock, A's physical samples and its
activation count agree after the visit. A read of the same interval still
passes the rate test in both copies. The occurrence check finds it
available after OZ and already consumed after ZHIR. The scope is an
offered native visit with the stated normalization and IL policy. This comparison
establishes dependence on B as the node providing the maximum. A
neighbor-specific pressure signal would need separate evidence.

<a id="waiting-emission-peer-action"></a>
### Can B's first action produce the pressure that A reads?

**Comparison fixed before evaluation.** Reuse the preceding closed pair,
its operator policies, histories and clock. Give both members initial EPI
1/4 and B initial pressure -2 in every copy. In the first pair of copies
keep IL pressure retention at 1/2. Vary only B's initial EN wait between
0 and 3. On advancing this count, 1 permits a free choice with B's stored
Si of 1, and 4 exceeds the EN limit of 3. Predict an IL or EN on B,
respectively. IL should halve its pressure. EN should preserve its pressure
and mix two equal forms. Both prefixes should leave B at EPI 1/4.

Per copy, offer one waiting Emission entry and one ordinary native visit
at the resulting endpoint. Before the ordinary visit A should have moved
from 1/4 to 3/8 during times 1 to 3/2, with the same grammar, unused
interval, activation count and waits (0, 1). B's waits should be (1, 1)
after IL and (1, 0) after EN. On the ordinary visit both nodes should be
free. Predict IL on B in both copies, and prepared pressure ratios for A
of 1/4 after the IL prefix and 1/8 after the EN prefix. Those ratios
should select OZ and ZHIR. Only ZHIR should rotate A and consume the
original growth interval.

**Control for the pressure change.** Repeat the same two preparations
with IL retention fixed at 1 for both visits. IL and EN should still
produce different words and waiting counts on B, but both should now
leave its pressure at -2. Predict a prepared ratio of 1/8 and a single
ZHIR consumption on A in both copies. All four branches use the real
builtin selection and dispatch paths with the same supplied horizon.

**Results at half retention.** The [paired action controls](../tests/operators/test_waiting_emission_peer_pressure.py)
found B's first returned glyph in its word and checked the waiting counts
and pressure left by that action. The waiting entry returns a receipt for
the held AL. The subsequent ordinary visit provides a decision trace for
both members. At its start A had EPI 3/8, pressure 1/4, phase zero and
the same two timed samples in both copies. Its word was `AL, IL, OZ, IL, AL`
with zero debt and one counted activation. Both candidate operators passed
the separate strict checks.

| Initial EN wait on B | First glyph on B | B pressure read at the next visit | A's prepared ratio | A's returned glyph | Change on A |
| --- | --- | --- | --- | --- | --- |
| 0 | IL | -1 | 1/4 | OZ | Pressure doubled to 1/2. The growth interval remained available. |
| 3 | EN | -2 | 1/8 | ZHIR | Phase advanced by 1/4 radian. The interval was consumed once. |

B's EPI stayed at 1/4 throughout both branches, including its equal-form
EN. On the second visit B executed IL in both, leaving pressures -1/2 and
-1. Using those later pressures would predict OZ twice. The recorded
ratios instead use B's pressure at preparation and lie on opposite sides
of the configured cut 0.133. The different initial wait therefore selected
a real action on B whose pressure effect reached A through the population
maximum. The visits, initial waits and selector policy are inputs.

**Rejected control at unit retention.** The prediction of two further
ZHIR returns used an inadmissible factor. The [factor contract](../src/tnfr/operators/factor_contracts.py)
requires `0 <= IL_dnfr_factor < 1`. With wait 0 the first IL rejected
before the held AL began. With wait 3 the EN and held AL completed, then
the second visit rejected at B's IL before A dispatched. Neither branch
produced an outcome for the proposed equal-pressure comparison. The failed
visits advanced their waiting counts. The clocks remained at 1 and 3/2,
respectively, and both consumption ledgers stayed empty.

There is also an exact obstruction for this preparation. At pressure -2
the IL kernel returns `-2*f`, where `f` is the admitted retention.
Multiplication by two is exact for every such binary64 value, so keeping
-2 would require the excluded value 1. Keeping the same *selector choice*
has a weaker requirement. At retention 31/32 the exact ratio after IL
would be 4/31. Its binary64 rounding remains below 0.133, as does 1/8
after EN. This calculation predicts the base proposal only.

<a id="waiting-emission-phase-return"></a>
### Can A's choice affect B's form through their edge?

**Comparison fixed before evaluation.** At the two completed half-retention endpoints, B's EPI is
1/4 and A's is 3/8. Their phases coincide after OZ and differ by 1/4
radian after ZHIR. Offer B one [compatibility-filtered Reception](../src/tnfr/operators/reception_selection.py)
at time 3/2 with phase tolerance 1/8 and relative capacity tolerance 1.
The latter admits the capacity pair (0, 1). With EN half mixing, predict
5/16 on B when A is selected and 1/4 when B abstains. On a copy of the
ZHIR endpoint, a phase tolerance of 1/2 should restore the selection and
the 5/16 result. This asks whether the earlier B-to-A effect can return
through an incident source read on a separately offered EN.

The [three dispatch controls](../tests/operators/test_waiting_emission_peer_pressure.py)
used the actual OZ and ZHIR endpoints. The two ZHIR attempts started
from separate copies of the same state. B had zero capacity in every case.
The tolerance of 1 admits that capacity difference at equality.

| A's last action | Phase gap (rad) | Allowed gap (rad) | Selected source for B | B's action and final EPI |
| --- | ---: | ---: | --- | --- |
| Dissonance (OZ) | 0 | 1/8 | A | One Reception (EN), 5/16 |
| Mutation (ZHIR) | 1/4 | 1/8 | None | Abstention, 1/4 |
| Mutation (ZHIR), same endpoint | 1/4 | 1/2 | A | One Reception (EN), 5/16 |

In the two committed actions B read A's EPI of 3/8 across the edge.
Half mixing with B's 1/4 gives 5/16. A kept its form and word, and the
clock stayed at 3/2. The narrow ZHIR attempt stopped at source selection.
The optional activity tracker reported an empty tuple in both successful
reads because A was below its 1/2 EPI threshold. The Reception observation
recorded A as the selected source and 3/8 as the value actually read.
The wider tolerance restored the action with B's pressure and grammar
held fixed. The two directions have different causes. B's earlier action
affected A through the selector's population pressure maximum. A's phase
then determined whether B could read its neighbor at an offered Reception.
The source rule determines who can contribute at that instant. The caller
still determines when the rule is invoked.

<a id="waiting-emission-sense-reading"></a>
### Does the free choice persist with a measured Sense Index on A?

**Comparison fixed before evaluation.** Return to the two half-retention
preparations immediately after held AL, before the free visit. Keep B's
stored Sense Index at 1 to preserve its own decision. In each copy compute
the [Sense Index](../src/tnfr/metrics/sense_index.py) on the current pair
and write only A's reading in place of its prepared zero. Keep the same
selector, limits, histories, clock, positive growth interval and node order.
Offer one native visit per prefix. The preceding stored-zero tests supply
the matched controls. No further EN attempt is needed to test the choice.

At this boundary A has maximal capacity, both phases are equal and A's
relative pressure D is 1/4 or 1/8. For nonnegative normalized weights,
the ideal reading is S = alpha + beta + gamma(1 - D) = 1 - gamma D.
Hence S is at least 3/4 on both preparations. The default selector gives
Coherence (IL) priority at S >= 1/2. Predict two actual IL actions on A.
Its pressure should halve from 1/4 to 1/8, phase should stay zero and
the interval from 1 to 3/2 should remain unconsumed despite its positive
growth. Verify both normalized input readings, the real dispatch and
the two post-visit words. This contrast isolates the origin of A's input.

The [measured-index controls](../tests/operators/test_waiting_emission_peer_pressure.py)
recorded S near 0.98542511 after B's IL prefix and 0.99271256 after B's
EN prefix. A requested and executed IL on both visits, as did B. A's
pressure fell to 1/8, its phase stayed at zero and its EPI stayed at 3/8.
Its growth samples at 1 and 3/2 survived with an empty consumption ledger.
The tested OZ/ZHIR difference therefore depended on A's stored zero.

**Obstruction for two members.** Consider a closed pair immediately
after a [held episode](../src/tnfr/operators/emission_episode.py) on A
alone. Take the admitted held capacities and pressures through the next
selector preparation, before any further update. Use the measured Sense
Index with default weights and the free [default base choice](../src/tnfr/dynamics/selectors.py).
A's positive rate requires positive capacity and pressure. To keep B's row
stationary, the episode requires zero capacity or zero pressure on B.

- If B's capacity is zero, A's relative capacity is one. Even at opposing
  phases, A's index is at least the capacity weight (about 0.7585), above
  the high-index cut of 1/2. The base proposal is IL.
- If B's pressure is zero, A's relative pressure is one. Even a low index
  then selects OZ because one exceeds the pressure cut of 0.133.

These cases exhaust the admitted pair. With fresh readings and those
defaults the base selector cannot propose Mutation for A on that visit.
The result concerns the proposal before grammar, lag overrides or
supplementary triggers. Those mechanisms have their own admission rules.

The [waiting-driven entry](../src/tnfr/operators/waiting_emission.py)
requires an ordered pair. The following comparison uses the public
[held episode](../src/tnfr/operators/emission_episode.py) to distinguish
the two stationary roles on a larger support. The caller supplies its entry.

<a id="triple-measured-mutation"></a>
### Can a held Emission supply the interval for a measured Mutation in a triple?

**Admissible region.** Use one emitting member A with capacity `c_A>0`,
pressure `p_A>0` and signed rate `r=c_A*p_A>1/8`. Let B carry capacity
at zero pressure and C carry pressure at zero capacity. Their form rates
then vanish throughout the hold. Write `u=c_A/max(c)`, `D=p_A/max(|p|)`
and let `h` be A's wrapped angular distance from the direction of its
neighbors' resultant, divided by pi. Require a nonzero resultant here.
The fresh default base proposal is Mutation (ZHIR) when

    D <= 0.133    and    alpha*u + beta*(1-h) + gamma*(1-D) <= 1/4.

The ordinary free visit also needs available waiting counts, admissible
grammar and fresh, unused growth on A. For the held Emission (AL), A must
pass strict basal capacity and latent-form admission at both ends. These
requirements all refer to the same preparation.

**Comparison fixed before evaluation.** Take a simple undirected triangle
with unit edges AB, BC and AC. Remove only AC for the connected path control.
Keep the visit order A, B, C. Both graphs have the same initial members:

| Member | EPI | Capacity | Pressure | Phase (radians) | Supplied grammar prefix |
| --- | ---: | ---: | ---: | ---: | --- |
| A | 1/4 | 1/2 | 3/8 | 0 | AL IL OZ IL |
| B | 11/32 | 6 | 0 | 0 | AL IL |
| C | 11/32 | 0 | -3 | 2 pi/3 | AL IL |

Start at time 1 with no supplied growth interval. Use the admitted scalar
Euler flow, binary64, one worker, seed 43, no Gamma or pressure refresh,
strict grammar in raise mode, latent EPI ceiling 1/2 and a fixed ZHIR
phase shift of 1/4 radian. Use the default selector cuts and Si weights.
Retain the signed growth threshold 1/8 and the policy that consumes a
timestamped interval when ZHIR actually runs. Set AL and EN waiting limits
to 2 and 3. Each member starts with zero waits except C's EN wait of 3.

For each graph offer exactly one [held episode](../src/tnfr/operators/emission_episode.py)
on A for 1/2, compute Si from the resulting state for all three, then offer
one ordinary native batch at the endpoint. The positive rate 3/16 predicts
A's growth from 1/4 to 11/32 at time 3/2. The growth interval must come
from the engine. B and C retain 11/32. No waiting-driven pair entry is used.

A has `u=1/12` and `D=1/8` in both preparations. In the triangle its
neighbors have phases 0 and 2 pi/3. Their unit phasors sum in direction
pi/3, giving `h=1/3`. On the path A sees only B, giving `h=0`. The
triangle's ideal Si is `alpha/12 + 2*beta/3 + 7*gamma/8`, about
0.236327. Removing AC increases it by `beta/3` to about 0.297378. The
first falls below the low-index cut of 1/4. The second falls between that
cut and 1/2, with B aligned for Resonance (RA). B's maximal capacity puts
its reading above 1/2 in both. C's waiting count requests Reception (EN).

Predict the returned words ZHIR, IL, EN and RA, IL, EN across A, B, C.
Only the triangle should consume A's interval from 1 to 3/2. Check both
source readings against the formulas, A's live grammar and returned event,
its ledger and phase, both peer dispatches, and the clock. The budget is
these two prepared comparisons. The AL duration and visit are caller inputs.

**Observed at the visit.** The [two engine cases](../tests/operators/test_emission_triple_mutation.py)
returned all three predicted actions. A began with an empty timed history.
On both supports its single AL activation recorded the form samples
`(1, 1/4)` and `(3/2, 11/32)`. Their signed rate was 3/16, above the
required 1/8. A passed the strict Mutation preconditions in both cases.

| Edges | Measured Si on A | Actual actions on A, B, C | A's phase after the visit | A's growth interval |
| --- | ---: | --- | ---: | --- |
| AB, BC, AC | 0.23632666129301907 | ZHIR, IL, EN | 1/4 rad | Consumed once |
| AB, BC | 0.2973778120974721 | RA, IL, EN | 0 rad | Unused |

Both peer indices agreed across the two graphs. B requested Coherence (IL)
from its measured state. C executed Reception (EN) when its prepared wait
counter advanced from three to four against a limit of three. All three
forms ended at 11/32, both peer ledgers were empty and the clock stayed at 3/2.
The edge AC changed A's reading of its neighbors' phases while the two
population maxima stayed fixed. That change carried A across the 1/4
selector cut. With A alone its relative pressure is one. With one stationary
peer the pair obstruction above applies. Three is therefore the smallest
connected support for this particular A-only hold, stationary-peer condition
and fresh default base choice. The triangle and grammar prefixes were prepared.

**What sets the time?** Let `s` denote elapsed time from AL entry. Under
the held law A's ideal form is `1/4 + (3/16)s`. Its rate, the phases and
the normalized pressure and capacity stay fixed. At every endpoint strictly
inside the latent domain (`0 < s < 4/3`), the ideal signed secant is 3/16
and the same triangle Si is below 1/4. Those two tests alone select no
first positive endpoint. This calculation concerns the real-valued chart.
The engine run evaluated the represented endpoint at `s=1/2`. The initial
peer forms were chosen to match A there. The supplied visit establishes
which operator acted at that time, while the origin of the visit remains open.

<a id="triple-reception-neutral-crossing"></a>
### When does Reception leave C's form unchanged?

**Prediction fixed before evaluation.** Use the same unit triangle, member
order, held Emission (AL), strict grammar, waiting counts, phase shift,
binary64 Euler solver and seed 43 as above. Start the clock at 1. Vary only
C's entry form. On each fresh graph an external observer reads the entry
forms and held rate, then supplies a duration to AL and one native visit at
its endpoint. Recompute the Sense Index before the visit. The comparison
has three cases, each with one hold and one visit. The late endpoint at
`s=1/2` is prior evidence. No scan or change of mixing is needed.

For elapsed time `s`, A's form is `a + r*s` with `a=1/4` and
`r=3/16`. B and C have constant forms `b` and `c`. The signed input
to Reception (EN) on C is `R(s) = (a + r*s + b)/2 - c`. At AL entry
it is negative in both preparations. Its slope is 3/32, so its only
positive zero is `s=(2*c-a-b)/r` within the admitted latent interval.
The real unclipped EN increment is `m*R(s)` for the configured mix `m`.

| C at entry | Supplied duration | Predicted A, B at EN | Predicted neighbor mean | Predicted contrast |
| ---: | --- | --- | ---: | ---: |
| 41/128 | First root, 1/4 | 19/64, 11/32 | 41/128 | 0 |
| 11/32 | First root, 1/2 | 11/32, 11/32 | 11/32 | 0 |
| 11/32 | Common time, 1/4 | 19/64, 11/32 | 41/128 | -3/128 |

In every case predict one Mutation (ZHIR) on A, one Coherence (IL) on B
and one EN on C. C's waiting count makes EN due at the offered visit.
Record C's actual source identities and forms, the mix, the rounded form
after EN, the executed glyph and grammar. Use the exact affine increment
for the represented mix as the rounding reference. Distinguish the
observer's entry read, the caller's visit, and EN's later read. A neutral
form alone cannot establish whether C received. Stop if the sources, the
operator sequence or the crossing disagree with the prediction.

**Actual reads and actions.** The [native EN comparison](../tests/operators/test_reception_neutral_crossing.py)
recorded the source values passed to the EN kernel after the actions on A
and B. C read B then A. It used the configured mix
`m=0.24145300700522387` in all three cases.

| C at entry | Elapsed time | Actual B, A at EN | Signed contrast | C after EN |
| ---: | ---: | --- | ---: | ---: |
| 41/128 | 1/4 | 11/32, 19/64 | 0 | 41/128 |
| 11/32 | 1/2 | 11/32, 11/32 | 0 | 11/32 |
| 11/32 | 1/4 | 11/32, 19/64 | -3/128 | 0.33809094514831506 |

The two neutral updates were exact in binary64. In the third the returned
form was `2^-57` below `c + m*R`, using the exact rational value of the
represented mixing coefficient. At the early root neither source had C's
form. Their mean did. In each case A consumed its own growth interval in
ZHIR, B executed IL, and C's word acquired EN even when its form stayed
unchanged. During AL its word was still AL IL and its EN wait stayed at 3.

The [held episode](../src/tnfr/operators/emission_episode.py) takes a
duration and constructs one flow segment. The caller then offers the
[native batch](../src/tnfr/dynamics/selectors.py), which advances C's EN
counter to 4 and dispatches the due action. At that dispatch the
[Reception kernel](../src/tnfr/operators/_reception_kernel.py) receives the
source snapshot. The endpoint reading therefore tests what C used to
update its form. The external observer determined when the visit was offered.

<a id="triple-reception-fixed-receiver"></a>
### Can a stationary neighbor move the neutral instant with C held fixed?

**Follow-up fixed before evaluation.** The three cases above cannot exclude
a timing rule depending only on C's entry form. Reuse the inspected
`c=11/32, b=11/32` root and common-time control. Allow one additional
held AL and one native visit, changing only B's stationary entry form to
25/64. Retain A's entire held row, C's own entry data and prepared history,
the same triangle, solver, selector, waiting policy and measurement. The
additional case uses a duration computed from the entry state as above.
The formula predicts a root after 1/4, with A at 19/64, B at 25/64 and
the mean at C's 11/32. At this same delay the earlier preparation read
a negative contrast. Require the actual source reads, unchanged C form,
and the same three executed glyphs. This tests dependence of the neutral
instant on a neighbor. It leaves the source of the visit as a separate
question. Stop on one result or a named failure.

The [fixed-C case](../tests/operators/test_reception_neutral_crossing.py)
returned ZHIR, IL, EN. At time 5/4, C read B at 25/64 and A at 19/64.
Their mean was exactly 11/32. EN left C at 11/32 with zero rounding error.
In the matched earlier visit with B at 11/32, the same A and C had given a
contrast of -3/128 and a downward EN update. Raising B by 3/64 moved the
first neutral instant from elapsed time 1/2 to 1/4. B's own form rate
was zero in both preparations. Thus C's initial state and A's growth alone
are insufficient to predict the neutral instant across this pair of cases.
The two forms used at the visit can identify neutrality there.

**What could C know at entry?** Even an entry reading of both incident
forms leaves an ambiguity if A's rate is unavailable. In the same ideal
held law, fix the entry forms of A, B and C at 1/4, 11/32 and 85/256.
Keep the support, capacities, phases, clocks and C's prepared word and
waits identical. Change only A's positive pressure from 3/8 to 9/32.
Its rate changes from 3/16 to 9/64. In either case A must gain 9/128
in form for the mean to reach C. The corresponding delays are 3/8 and
1/2. Both endpoints stay inside the latent chart. This is an algebraic
counterexample for prediction from the three entry forms. These two
preparations were not run in the engine.

A receiver that knows the signed incident rate could distinguish these
states. Two dated mean readings during the same uninterrupted affine law
would also determine that rate. An actual intermediate Reception could
change C's form or coincide with other operators that change the future
law. Any prediction from its history must use the resulting state and
establish which readings C really retains before the next visit.

<a id="triple-reception-retained-prediction"></a>
### Can C predict its next neutral instant after a real Reception?

**Comparison fixed before evaluation.** Use the unit triangle, grammar
prefixes, default mixing, waiting counts, seed 43 and scalar binary64
Euler flow of the [measured-index preparation](#triple-measured-mutation).
At time 1 set A's pressure to 1/4 in one graph and 1/8 in the other.
Keep the same forms on A, B and C (1/4, 11/32, 11/32), capacities
(1/2, 6, 0), B and C pressures (0, -3), phases and empty timed histories.
Measure the Sense Index and offer one ordinary native visit **before** any
held Emission. The low-index Mutation request on A should abstain for lack
of growth evidence. Expect Coherence on B at zero pressure and the due
Reception on C. Neither peer action should change A's rate.

At the post-visit cut compare C's full node record, its entries in both
waiting counters and the common clock. Check the actual action, the two
source forms and output independently of the memory comparison. Even a
receiver given both source forms and the time of this read sees the same
inputs. EN reads the common mean `M=19/64`. For mix `m=1/(1+pi)` as
represented, the binary64 blend predicts the shared stored form
`y=1497140137265973/2^52`. Use that stored value as the next initial
condition. No node state is reset after the visit.

Next the caller supplies exactly one A-only AL of duration 3/4 on each
graph, with one worker and no pressure refresh. B and C are stationary
during this segment. The live contrast is `M + r*s/2 - y`, where
`r` is A's held rate and `s` is time elapsed since the prior visit.
Writing `G=y-M>0`, the first neutral instants are `16G` for rate 1/8
and `32G` for rate 1/16. They straddle 3/4 and both precede A's
latent ceiling. At the common endpoint predict means of 11/32 and
41/128 respectively. Read the signed contrasts without another EN.
The budget is two prepared native visits and two held episodes. Close on
distinct signs with matched receiver records, a distinguishing local
field, or failure of the declared law or grammar.

**Observed receiver memory.** The [paired engine test](../tests/operators/test_reception_retained_prediction.py)
found equal complete node dictionaries on C immediately after EN. In both
graphs A's Mutation request abstained, B executed Coherence and C executed
Reception. The EN kernel actually read 1/4 from A and 11/32 from B, and C
changed from 11/32 to the same `y` above (about 0.3324318903).

| At the cut immediately after EN | Available information in these two preparations |
| --- | --- |
| C's node storage | Same form and kind, capacity 0, pressure -3, phase, Sense Index and acceleration. The stored word was AL IL EN, the last glyph was EN and the operator step was 3. Grammar debt and prior coherence also matched. |
| Time and waiting | The shared structural clock was 1. C's AL and EN counters in the graph were 1 and 0. Neither counter measured the change in the incoming forms. |
| Source and form history | The ordinary EN dispatch disabled source tracking. C had no source list or timed form samples. Its [source snapshot](../src/tnfr/operators/_reception_kernel.py) described what EN read at dispatch. The test observed that snapshot externally. |

The [native selector](../src/tnfr/dynamics/selectors.py) used the waiting
count to request EN and grammar to admit it. On this route a form-changing
EN [invalidates existing own growth samples](../src/tnfr/dynamics/_operator_form_history.py).
Storing the executed glyph distinguishes receipt from omission. It supplies
neither a dated incident mean nor a source rate.

| A's pressure | A's held rate | Derived first neutral delay | Measured neighbor mean at 3/4 | Measured mean minus C at 3/4 |
| ---: | ---: | ---: | ---: | ---: |
| 1/4 | 1/8 | 0.5689102447 | 11/32 | +0.0113181097 |
| 1/8 | 1/16 | 1.1378204895 | 41/128 | -0.0121193903 |

The roots follow from the affine law with the represented post-EN form.
The engine ran only to the common delay of 3/4. By then the faster arm had
passed neutrality and the slower arm had yet to reach it. C's own form was
constant in both holds. No second visit was offered. A deterministic
predictor using C's post-EN record, even supplemented with the time and
the two forms read at that EN, must give the same answer on these inputs.
The two distinct roots rule out exact prediction from those inputs on
this family. A rule given the initial gap and the future slope can compute
the root. How those inputs reach C and what triggers a visit are separate
mechanisms. The [receiver-return model](#reception-return-timing) uses the
receiver's own growth rate to recover a previous form and does not supply
the missing incident rate here.

<a id="dissonance-arrival-source-rate"></a>
### What does an arriving Dissonance reveal about the next Emission?

Use positive source pressure `p` on the deterministic multiplicative
branch of [Dissonance (OZ)](../src/tnfr/operators/dissonance.py).
For gain `g>1`, A's post-OZ pressure is `g*p` when A receives no
other pressure input. With phase-weighted propagation, C's single arrival from A
has magnitude `z=w*(g-1)*p`. Here `w` is the product of the outgoing
edge weight and the admitted phase weight. The
[propagation rule](../src/tnfr/dynamics/propagation.py) discards zero or
subthreshold contributions. For a positive delivery with known gain and
weight, `g*z/[w*(g-1)]` recovers A's post-OZ pressure in real
arithmetic. The subsequent form rate also depends on A's capacity.

**Comparison fixed before evaluation.** Use the previous unit triangle
and node order A, B, C. At time 1 their scalar forms are 1/4, 11/32,
11/32. B has capacity 6 and pressure 0. C has capacity 0 and pressure
-3. Retain A's grammar prefix AL IL OZ IL and AL IL on B and C. Offer
one strict public OZ to A, noise disabled, with the engine's default
gain `(pi+1)/pi` and ordinary phase-weighted propagation. The phase cut
is pi/2 and the minimum arrival magnitude is 0.05. In the original
orientation A and B are aligned and C is at 2 pi/3. At A pressure 1/2
and capacity 1/2 predict an arrival only on B and a nonzero B form
rate. Stop that control after OZ.

For the other four preparations place C at A's phase zero and B at
2 pi/3. Then `w=1` on AC and B is outside the phase cut. C can gain
pressure while its form stays stationary. All four have the same
support, clock, seed 43, strict grammar, unrefreshed pressure, and
binary64 scalar Euler flow with one worker. After reading the OZ
receipt, offer A one Emission (AL) lasting 1/2. Probe the signed
contrast `(x_A+x_B)/2-x_C` passively at its endpoint.

| A's pressure | A's capacity | Propagate OZ | Predicted arrival at C | Predicted A rate | Endpoint contrast sign |
| ---: | ---: | --- | --- | --- | --- |
| 1/4 | 1/2 | Yes | (g-1)/4 | g/8 | Negative |
| 1/2 | 1/2 | Yes | (g-1)/2 | g/4 | Positive |
| 1/4 | 1 | Yes | (g-1)/4 | g/4 | Positive |
| 1/2 | 1/2 | No | None | g/4 | Positive |

Both source capacities meet the basal AL floor of 1/2 and all resulting
A forms remain below its latent ceiling of 1/2. OZ adds one unit of
grammar debt after the stabilizing IL. AL may follow as a neutral
operator with this debt. Compare the local receipt and C's complete
node record before AL, the actual pressure and grammar on A, the
affected peers, and the subsequent held rates. The supplied opportunity,
phase preparation, capacity and pressure law remain explicit. The
budget is five OZ applications and four AL holds, with no intervening
native visit or EN. Close on the matched forecast and its capacity
control, an obstruction or a named mismatch.

**Observed at C and during the following Emission.** The
[public-operator test](../tests/operators/test_dissonance_arrival_growth.py)
compares C's stored records immediately after OZ and reads the forms again at
time 1.5. The contrast below is the mean form of C's two neighbors minus
C's own form. All rows use the same interval and initial forms.

| Preparation | Arrival magnitude at C | A's held form rate | Measured final contrast |
| --- | ---: | ---: | ---: |
| Lower pressure, capacity 1/2 | 0.07957747 | 0.16478874 | -0.00567782 |
| Higher pressure, capacity 1/2 | 0.15915494 | 0.32957747 | +0.03551937 |
| Lower pressure, capacity 1 | 0.07957747 | 0.32957747 | +0.03551937 |
| Higher pressure, propagation disabled | No entry | 0.32957747 | +0.03551937 |

C's arrival retained the source identifier, magnitude, phase weight and
edge weight. Given A's capacity independently, the rate inferred from
each of the three delivered signals equaled the engine's held rate exactly
for these represented inputs. The test uses the stored arrival magnitude
directly. The final A form was rounded below its ideal affine endpoint by
`2^-56` in the slower arm and `2^-55` in the faster arms. Both signs in
the table use the actually stored endpoint forms.

The first and third preparations left identical complete node records on C,
including the OZ arrival, and identical waiting counts for AL and EN on C.
Their opposite endpoint signs rule out a predictor of even that sign from C's
record alone across these two capacities. In the propagation-disabled control,
A still acquired the higher pressure and the same later rate as in the
second preparation. In the original phase orientation only B received the
arrival. B's capacity times its new pressure was 0.95492966, so an A-only
hold would have omitted a moving member. That control ended immediately
after OZ, as specified.

Only A acquired the new operator word. OZ raised A's outstanding U2
destabilizer count to one and AL preserved it. C's stored pressure and
arrival could change without an operator executing on C. The calculation
uses information present before AL, while an external caller supplies the
opportunity and duration. A local decision using that information remains open.

<a id="frequency-weighted-dissonance-growth"></a>
### Can a receiver use its own capacity to predict a neighbor's growth?

Use the same deterministic positive-pressure OZ branch, one source A,
positive capacities `a` on A and `c` on C, and known gain `g>1`. With
the [frequency-weighted propagation rule](../src/tnfr/dynamics/propagation.py),
a delivered increment has magnitude
`z=w*(g-1)*p*min(a,c)/max(a,c)` when `max(a,c)>=1e-10` and the
edge and phase weight product `w` is positive. A's subsequent held
form rate is `r_A=a*g*p`. Define the receiver's calculation
`L=g*c*z/[w*(g-1)]`. For `a<=c` the capacity ratio cancels and
`r_A=L`. For `a>=c` substitution gives `r_A=L*(a/c)^2`.
Thus L is a lower bound in the stated real-arithmetic model. A receiver
that knows the first ordering can predict the rate exactly without the
value of a or p. On the second branch, multiplying both a and p by the
same positive factor preserves z and scales the rate by its square,
where both states remain admitted. An independently supplied p would
give `r_A=g*c*w*(g-1)*p^2/z` on that branch. A receipt alone records
neither p nor the ordering.

**Comparison fixed before evaluation.** Retain the unit triangle, forms
(1/4, 11/32, 11/32), grammar prefixes and deterministic seed 43 of the
[phase-weighted study](#dissonance-arrival-source-rate). At structural
time 1, A and C have phase zero and B has phase 2 pi/3. B has capacity
6 and pressure 0. Fix A's pressure at 1/2 for the comparison. C starts
with capacity 1 and pressure 0. Change only A's capacity between 1/2
and 2. Offer A one strict public Dissonance with frequency weighting,
unit weight on AC, default gain, phase threshold pi/2, delivery threshold
0.05 and no noise. Before any further operation compare C's complete
node storage, its two waiting counts, the common clock, and the local
forecast L formed from C's own capacity and the labeled arrival with
known gain. Predict equal C records: both capacity ratios give the
factor 1/2 and the same arrival `z=(g-1)/4>0.05`. B is outside the
phase gate. Only A's grammar word acquires OZ.

Offer A and C a single joint Emission of duration 1/8 in each triangle.
Use the strict held scalar Euler path, one worker and no pressure
refresh. Both targets have positive rates and meet the basal capacity
floor 1/2. B stays stationary. With B and C's initial forms equal, the
initial contrast `D=(x_A+x_B)/2-x_C` is -3/64. Its held slope is
`(r_A+r_B)/2-r_C`, with the same positive `r_C=z` in both arms.

| A's capacity | Predicted A rate | Predicted contrast slope | Ideal contrast at 1/8 |
| ---: | ---: | ---: | ---: |
| 1/2 | g/4 | (2-g)/8 | -(g+1)/64 |
| 2 | g | (g+1)/4 | (2g-1)/64 |

Both target forms should remain below the strict latent ceiling of 1/2.
Compare the represented held rates with the pre-AL prediction, and the
stored endpoint forms with the individually rounded affine endpoints.
Use the actual forms to decide the contrast signs. Verify both target
grammar histories and B's unchanged word. The budget is two public OZ
applications and two joint AL episodes on the frozen preparations.
Close on the conditional prediction and reciprocal ambiguity, failed
admission or a named mismatch. Timing, capacity ordering and any use
of the forecast by a selector are independent of the two supplied holds.

**Result from the two joint Emissions.** In the
[public-operator test](../tests/operators/test_dissonance_arrival_growth.py),
C stored identical complete node records at time 1. Its waiting counts
also matched. The single frequency-weighted arrival was 0.07957747 in
both runs. Unlike the zero-capacity receiver in the previous study,
C grew at 0.07957747 units of EPI per unit of structural time throughout
each hold. The comparison therefore includes C's own motion.

| Capacity of A relative to C | Forecast L from C's record | Executed A rate | Contrast slope | Stored-form contrast at time 1.125 |
| --- | ---: | ---: | ---: | ---: |
| Half | 0.32957747 | 0.32957747 | +0.08521126 | -0.03622359 |
| Double | 0.32957747 | 1.31830989 | +0.57957747 | +0.02557218 |

The first rate equaled L exactly for the represented inputs. The second
equaled 4L. Even knowing the common prepared source pressure would leave
these alternatives indistinguishable without the ordering. The contrast
increased in both runs. Only in the second did the neighbors' mean form
overtake C during the hold. The observed signs use stored binary64 forms.
A's endpoint lay below its ideal affine value by `2^-57` and `2^-55`
respectively. C's endpoint lay below its ideal value by `2^-57` in both.

Both joint Emissions were admitted. A ended with AL IL OZ IL OZ AL and
one outstanding U2 destabilizer. C ended with AL IL AL and zero debt.
B retained AL IL and its form. This establishes a conditional prediction
available to an observer of C, and a counterexample to recovering the
capacity ordering from the same local record. The gain, positive-pressure
multiplicative branch (`p>1e-9`), held law and structural time interval
are part of that claim. The [receiver decision comparison](NATIVE_OPERATOR_DYNAMICS.md#native-receiver-choice-after-dissonance)
tests how a delivered pressure change affects C's next native action
under a different initial pressure and waiting history.

<a id="fifth-return-pressure-robustness"></a>
## How much pressure variation can a fifth return tolerate?

In the [translated-clock comparison](NUL_SYNTHESIS.md#translated-fifth-return)
two members independently chose the same fifth duration d =
`0x1.9a2581768d3aap-1`. Both reached the stored target y = 5/16
from x = 5/32, before the closing Resonance (RA). To distinguish
individual from collective recovery, keep this actual decision and
impose changes to the two held pressures immediately before Emission
(AL). This intervention measures the response to a disturbance after
endorsement. It does not establish how a member would choose its time
if it encountered the disturbed pressure earlier.

### Observables and pressure domain

Write L = `0x1.8f778e2d17530p-2` and H = `0x1.8f778e2d17532p-2`
for the acquired pressures. In this interval q = 2⁻⁵⁴ is one spacing
in pressure, and v = 2⁻⁵⁴ is one spacing in EPI at y, in their respective
units. Read each stored endpoint before RA and both forms after RA.
Use two declared criteria, exact equality to y and absolute error at
most v, inclusive. For the wider comparison allow binary64 pressures
p₁ = L + a and p₂ = H + b, with |a|, |b| ≤ 1/64. The balanced line
b = −a and the common shift b = a have the same per-member disturbance.

With held capacity 1/2 the exact endpoints are x + dpᵢ/2. Their
half-weighted mean differs from y by B + d(a + b)/4, where
B = d(L + H)/4 − x ≈ −3.27 × 10⁻¹⁸ EPI. Over the full independent
box of radius r, the worst absolute mean error is exactly |B| + dr/2.
Both pressures moving down attain it. Along the balanced line the
exact mean is constant, while the two individual responses separate
by an additional d|a| when the lower pressure moves down.

### Which returns survive binary64 rounding?

The [held response](../src/tnfr/research/pooled_pressure_response.py)
uses the engine's Euler increment and half-weight neighbor blend.
Throughout the wider box the product d(pᵢ/2) has spacing v/2 and the
AL endpoint has spacing v. Nearest-even rounding therefore perturbs
each exact endpoint by at most 3v/4 (v/4 on multiplication and v/2
on addition). Along the balanced line |B| < v/4. The mean of the two
stored endpoints is thus strictly less than v away from y. That mean
is on the half-v grid, so its only possible offsets are −v/2, 0 and
+v/2. RA rounds all three to the even target y. This proves exact joint
recovery for **every representable balanced pair in the stated range**.
Individual recovery has no such guarantee.

For sharper local bounds let C = (L + H)/2, p = C + kq, and N denote
rounding to the nearest integer, ties to even. In these units, the AL
offset in EPI spacings is
`j(k) = N(N(beta + d*k*q/v)/2)`, with beta = 2B/v.
The product grid is anchored at x, an even multiple of v/2, and the
endpoint grid at y, an even multiple of v. The RA result has offset
`N((j₁ + j₂)/2)`. Thus exact joint recovery requires |j₁ + j₂| ≤ 1,
and recovery to one EPI spacing requires |j₁ + j₂| ≤ 2. At the next
half-integer the tie rounds to an offset of two.

For a common pressure shift of kq from the baseline (L,H), the two
endpoint offsets and the pooled offset at the limiting cases are

| k | −3 | −2 | −1 | 0 | +2 | +3 | +4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lower member after AL | −2 | −2 | −1 | 0 | 0 | 0 | +1 |
| Higher member after AL | −1 | 0 | 0 | 0 | +1 | +2 | +2 |
| Both after RA | −2 | −1 | 0 | 0 | 0 | +1 | +2 |

Both rounded maps are nondecreasing in each input. The two common-shift
corners consequently bound every pair of independent changes inside
the same box. The largest guaranteed symmetric radius for exact joint
recovery is q, or 2q with one-spacing observation error allowed. For
both individual endpoints the corresponding radii are zero and q. These
are representable grid radii around the acquired mixed pair.

### Prospective operator comparison

Use six fresh mixed seed-83 preparations with the same reference start
zero, epoch 5/2, fixed label order, ordinary votes and locally certified
fifth duration as in the translated-clock study. Change only the held
pressures between endorsement and the fifth AL. Predict the unaltered,
common −q, −2q and −3q results in the table. At r = 1/64, predict AL
offsets (−112740213302095, +112740213302095) and joint offset zero for
(a,b) = (−r,+r). For (+r,+r) predict (+112740213302094,+112740213302095)
and joint offset +112740213302094. These two arms have equal disturbance
magnitudes. The first also provides a direct within-run observation of
both constituents immediately before RA changes them.

Bind the original decision and the imposed pressures separately. Verify
the actual held rates, elapsed time, pre-RA endpoints, native closing
RA, grammar and target readings in the
[paired-pressure experiment](../tests/operators/test_pooled_pressure_robustness.py).
One fail-fast evaluation allows six starts, at most 30 joint ALs,
36 joint RAs including the openings, and 18 joint OZs. Stop at the first
failed prediction or the fifth closing RA in each arm. No replay.

### Observed constituent and joint recovery

All six pairs acquired the same fifth duration, 0.8010673958984758,
with identical votes and receipts. Every measured rate equalled half its
imposed held pressure. All six closing RAs ran at the same exact time.

| Imposed pressure changes | Member A after AL | Member B after AL | Each member after RA |
| --- | ---: | ---: | ---: |
| None | 0.3125 | 0.3125 | 0.3125 |
| Both −q | y − v | y | y |
| Both −2q | y − 2v | y | y − v |
| Both −3q | y − 2v | y − v | y − 2v |
| A −1/64, B +1/64 | 0.30624166096954314 | 0.31875833903045686 | 0.3125 |
| Both +1/64 | 0.3187583390304568 | 0.31875833903045686 | 0.3187583390304568 |

The wide balanced arm shows what the actual RA contributed. Neither
constituent reached the target during AL. Their opposite departures
preserved the mean, and RA wrote the target to both constituents. With
the same positive pressure change on both, RA again gave them a common
form, this time above the target. Equalizing the forms is therefore
insufficient for recovering their previous value. The balanced interval
is covered by the rounding proof above. The six trajectories verify
specific points under live operator and grammar admission.

Three tests passed. Across the six preparations the engine executed
30 joint ALs, 36 joint RAs and 18 joint OZs. IL issued 24 advisories
about the configured 0.800 pressure bound (0.921 and 0.848 during the
prefix). Per-member readings, exact residuals and words are retained in
`artifacts/pooled-pressure-robustness-20261129/result.xml`. The reviewed
pre-run source ZIP has SHA-256
`0c3ee1b244f7c0e80a620137b3385348af5ebc53aa8ccad2adb03d8dafdf1a56`.

<a id="directed-pressure-return"></a>
## What can a member infer when the two Dissonance contributions differ?

Move the [controlled pressure change](#fifth-return-pressure-robustness)
to the end of the fourth Emission (AL), before its closing Resonance
(RA) opens the fifth pressure vote. The prepared seed-83 unit edge,
phases, forms, capacity 1/2, ordinary strict vote below 0.4, zero
forcing, fixed clock epoch 5/2 and earlier four returns remain the
same. The experimenter changes the pressures at that boundary. The
members receive neither the intervention label nor a promise about
their pressure sum. Their earlier pressure forecasts cannot establish
the new state after this write.

### Mean and contrast through the native operators

Let a and b be the respective pressures before the vote. On the
positive, noise-free, aligned branch both request Dissonance (OZ).
Write g for its default gain and m(p) = fl(gp) − p for the directed
increment. Both magnitudes exceed the propagation floor. The
[simultaneous OZ](../src/tnfr/operators/_dissonance_stage_kernel.py)
stores z₁ = fl(fl(ga) + m(b)) and z₂ = fl(fl(gb) + m(a)). The
receiver can reconstruct its own outgoing magnitude from its own
pressure. Its incoming magnitude is the fresh contribution from the
other member. The subsequent Contraction (NUL), Coupling (UM) and
Coherence (IL) multiply each z by 2, 3/4 and 1/2 in that order with
the engine's intervening rounding.

In exact real arithmetic the final mean is (3/4)(2g−1) times the
initial mean, and the final difference is 3/4 of the initial
difference. A balanced intervention can therefore change the contrast
while leaving the final mean equal to that of the unperturbed pair.
For the actual fourth pressures L = `0x1.4570d1b60250cp-2` and
H = `0x1.4570d1b60250dp-2`, the rounded updates predict the same
relation between the two preparations. Starting from a = L − 1/64
and b = H + 1/64, A and B send `0x1.89fdfc9e6fc8cp-4` and
`0x1.b2bc5d7a0359cp-4`, respectively. Their post-IL pressures are
`0x1.83778e2d17530p-2` and `0x1.9b778e2d17532p-2`, precisely
−3/256 and +3/256 relative to the respective unperturbed outputs.

### Receiver-local timing and indistinguishable pressures

Give each member its own pre-vote pressure, fresh addressed receipt,
gain, post-IL pressure, entry EPI x = 5/32 and the current native time
s. Use the [fresh receipt inverse](../src/tnfr/research/pooled_receipt_clock.py)
on the stated donor range [0.3,0.5]. Each outgoing magnitude in this
comparison admits three distinct donor pressures. Each member can
reconstruct both magnitude classes from its incoming and outgoing
values. Swapping members transposes the same set of compatible pairs.
All candidates in the studied classes would request OZ. For a
**private** certificate hold the member's own pressure fixed and test
all compatible peers. For a **common** certificate require a duration
valid over all compatible pairs, so that both members can independently
select the same earliest duration. No comparison of their true hidden
pressures supplies the answer.

On the native clock the actual balanced pair admits the unique exact
return d₀ = `0x1.9a2581768d3aap-1`. Yet replacing b by b − 2⁻⁵⁴
leaves A's own readings and receipt unchanged and produces a pair
with no exact admissible duration. Replacing a by a + 2⁻⁵⁴ does the
same for B. Both alternatives lie within the independent disturbance
box. Even if the requirement on representing the time of closure were
removed, the private exact-duration sets would be disjoint here. In
units u = 2⁻⁵³ they are {d₀ + u} at A and {d₀ − u} at B. This tests
what the receipts establish when conservation of the mean is unknown.

Compare two ways of resolving this refusal on the same pair:

- With the [one-spacing EPI criterion](#fifth-return-pressure-robustness),
  all compatible pairs admit native durations d₀ − 2u, d₀ and d₀ + 2u.
  The earliest should return the actual pair to 5/16 − 2⁻⁵⁴ after RA.
- With exact EPI required, route each member's own fresh radius-one
  `C_dispersion_local_after` measurement from the fifth IL. The
  [stage observation](../src/tnfr/operators/_coherence_stage_kernel.py)
  sees both post-IL pressures on this two-member edge. The predicted
  scalar `0x1.f1116c8004bcap-1` leaves two pre-OZ donor pairings with
  the same post-IL pressure pair. The two incompatible witnesses give
  `0x1.f1116c8004bccp-1`. Exact delivery should therefore allow both
  members to certify d₀. Routing the scalar is an explicit research
  policy. OZ never transmits this observable or the candidate duration.

### Prospective receipt and Coherence comparison

Use five fresh preparations and perform every fifth decision in the
same signed native clock s = t − 5/2. Reacquire the four earlier ALs
from each real history. Apply the [directed-receipt calculation](../src/tnfr/research/directed_receipt_clock.py)
to the new interaction. Keep the second IL delivery in the prefix.
Mask the fifth dispersion except in the single exact-readout arm.
Record the pressure at every stage, both local receipts, local timing
certificates and the final forms. Require bilateral agreement to emit.

| Preparation and permitted evidence | Predicted fifth decision |
| --- | --- |
| Unperturbed, exact EPI, receipts | Choose d₀ and recover 5/16. |
| Balanced, exact EPI, receipts | Both members decline. Stop after the fifth IL at 5/32. |
| Balanced, one-spacing EPI, receipts | Choose d₀ − 2u and reach one EPI spacing below target. |
| Both inputs raised by 1/64, exact EPI, receipts | Choose `0x1.86ed4b981e928p-1` and recover 5/16. |
| Balanced, exact EPI, receipts and exact fifth IL reading | Choose d₀ and recover 5/16. |

The [fail-fast experiment](../tests/operators/test_directed_receipt_return.py)
allows five graph starts, at most 24 joint ALs, 29 joint RAs and 15
joint OZs. Stop on a failed prediction or after the fifth refusal or
closing RA in each arm. No replay or sixth opportunity.

### What passed through the operators and what each member could decide

The balanced and baseline runs had exactly equal sums of represented
pressures after each of OZ, NUL, UM and IL. At the final IL the
balanced A was 3/256 below its baseline and B was 3/256 above its
baseline. The mean at this boundary was about 0.390104505064147 in
both runs. The initial contrast was supplied before the vote. The
canonical operators carried it into the timing decision.

| Inputs to the fifth decision | Common duration selected | Stored EPI at the end |
| --- | ---: | ---: |
| Baseline, exact with receipts | 0.8010673958984758 | 0.3125 |
| Balanced, exact with receipts | Neither member endorsed a duration | 0.15625 at refusal |
| Balanced, one spacing with receipts | 0.8010673958984755 | 0.31249999999999994 |
| Balanced, exact with receipts and IL reading | 0.8010673958984758 | 0.3125 |
| Both inputs raised, exact with receipts | 0.7635291693871169 | 0.3125 |

The three balanced runs produced the same directed receipts, four
pressure rows and native IL readings. With exact recovery required
and the IL reading withheld, even the private menu at each member was
empty. When each received its own exact IL reading, both independently
selected the same duration. Their AL endpoints were 0.3078062457271573
and 0.3171937542728427. Closing RA wrote 5/16 to both. IL distinguished
the final pressure pair sufficiently for timing while leaving two
pre-OZ pairings compatible. The nearest incompatible dispersion score
lies only two binary64 spacings from the observed score. The exact
readout result assumes its stated precision.

The three tests passed. Across five preparations the engine executed
24 joint ALs, 29 joint RAs and 15 joint OZs. IL issued 25 pressure
advisories against the configured 0.800 bound. The per-member menus,
stage pressures, observations and words are retained in
`artifacts/directed-pressure-return-20261130/result.xml`. The reviewed
pre-run source ZIP has SHA-256
`0774147892029142576f5d6a06e25d3e05296d57233709f6b34728297241a00b`.

<a id="initially-unequal-silent-return"></a>
## Can two initially unequal pressures time two returns through a silent vote?

The preceding [fifth return](#directed-pressure-return) inserted a contrast
late in the trajectory. Here initial Coherence (IL) takes raw pressures
2(23/64) and 2(25/64) to 23/64 and 25/64. Exchange the two pressures in
the mirror preparation. Keep forms 5/16 ± 1/512 in node order, capacity
1/2 at both sites, aligned phase, seed 83, one symmetric unit edge, zero
initial native time, no forcing, deterministic default Dissonance (OZ)
gain and the same grammar, transmission floor and stage factors as in the
[fifth-return preparation](#directed-pressure-return). All later pressure
changes must come from actual operators.

### Prospective timing and erasure comparison

Use the ordinary Resonance (RA) request threshold 0.4, the exact pooled EPI
target 5/16 and the earliest duration both receivers certify. Each cycle
begins with RA and its vote, followed by any admitted OZ, Contraction (NUL),
Coupling (UM) and IL. The held Emission (AL) uses the two actual post-IL
rates. Its terminal RA pools the two forms and opens the second vote. Both
IL dispersion readings are withheld from both timing decisions.

* At the first vote both members request OZ. Each receives a distinct
  addressed contribution and infers two exact timing choices over six
  possible post-IL pairs. Predict the earlier duration
  `0x1.5b9993d594272p-1`. Its two individual AL endpoints differ,
  and the terminal RA should store 5/16 at both sites.
* All six pairs already have both pressures at least 0.4. Each member
  must observe that the next eligible round closed, its local grammar
  advanced only by RA, and its addressed inbox received no contribution.
  Predict zero additional exclusions from the silence, four distinct
  pairs after the rounded silent suffix, and the sole certified duration
  `0x1.cf776fc770344p-1` for a second pooled return to 5/16.
* Compare retaining the first addressed magnitude with erasing that field
  after the first decision. In both arms each member retains its own pre-OZ
  and post-IL pressures, entry form, initial clock, elapsed first duration
  and the known selection rule. These are exact binary64 observations.
  The erased reader has no access to either inbox, the partner's pressure,
  aggregate vote, diagnostic log or orientation of the chosen inputs.
  Predict nine possible donor pressures at each site from its local pressure
  update, three after using the elapsed duration, and one common magnitude
  among those three. Test reconstruction against the actual first receipt
  only after the independent proposals.

For the erased reader, let q = 2⁻⁵⁴ and let a and b denote the local and
unknown peer pre-OZ pressures. The directed reader's public donor chart
is the represented interval [0.3, 0.5]. Let g be the represented gain,
G the rounded product ga and r the local post-IL pressure. The difference
between the rounded gb and b is exact by Sterbenz's lemma. Rounding gb,
settling the OZ sum and rounding the effective 3/4 suffix product each
incur at most q on this chart. Consequently

```text
|r − (3/4)(G + (g−1)b)| ≤ (5/2)q.
```

Enumerate every grid point b in this bound and forward the actual staged
arithmetic. Then reproduce the first policy for each surviving magnitude
and retain only histories selecting the observed earliest duration. This
tests the loss of the raw receipt while preserving a possible alternative
source of its information. The [decoder](../src/tnfr/research/erased_directed_receipt.py)
and [silent continuation](../src/tnfr/research/directed_receipt_clock.py)
use only the specified local inputs. The post-IL pressure and the elapsed
duration remain exact when dispersion is masked.

The [prospective test](../tests/operators/test_initially_unequal_silent_return.py)
permits four fresh preparations (stored/erased × both pressure assignments),
eight joint ALs, twelve RAs and four OZs in total, and one graph-free invalid
timing control. Freeze the reviewed source before the first graph, stop at
the first failed prediction or each second closing RA, and keep its result.
The measured outcome here is two pooled returns under the declared timing
policy. Longer recurrence and selection of that policy are separate questions.

### Two returns after erasing the original receipt

All four native preparations passed. In the orientation with A initially
at 23/64, its first incoming magnitude was 0.12433979929054328 and B's
was 0.11439261534729978. The first IL left their pressures at
0.44858056097838234 and 0.47201806097838234. Both inferred the first
duration 0.6789060781685079. At its end the two forms were
0.30852203469823136 and 0.3164779653017686. The closing RA stored
5/16 at both sites and both abstained from OZ. All six compatible
pre-vote pairs already implied abstention.

| Information at the second decision | Compatible histories and observed action |
| --- | --- |
| First receipt retained | The rounded silent suffix left four distinct pressure pairs. The sole duration common to all four was 0.9052081042246773. |
| First receipt erased | At each site the local pressure update left nine possible first donors. Applying the observed first duration left three, all producing the same addressed magnitude. Each receiver reconstructed its own first receipt and independently chose the same second duration. |

In both arms the second AL again ended with unequal forms, and RA pooled
them to 5/16 at native time 1.5841141823931852. Swapping the two starting
pressures reversed the directed roles and preserved both return times.
The exact IL dispersion was unused throughout. The eight joint ALs, twelve
RAs and four OZs ended within budget. The graph-free timing control passed.
IL issued eight pressure advisories at its configured 0.800 level.

The incoming signal informed the first decision. At the second, its
information could be recovered from other exact local records under the
known earliest-duration policy. The experiment establishes coordination
through one silent round on this prepared edge. Its evidence leaves open
how much history the members need and how precise that history must be.
The [bibliographic method](BIBLIOGRAPHIC_METHODS.md#unequal-receipt-memory)
allows a common action even when the original magnitude is ambiguous.

Per-member candidates, menus, forms and operator words are in
`artifacts/initially-unequal-silent-return-20261130/result.xml`.
The reviewed pre-run source ZIP has SHA-256
`8d880e4e381b185888e0670e35356d19b5dac3c6588a7e78a8d14408120c9c6e`.

<a id="coarse-receipt-and-next-opportunity"></a>
## Which second action can a member guarantee, and what can trigger another action?

### One coarsened pressure record

Use the [initially unequal preparation](#initially-unequal-silent-return),
binary64 arithmetic, native clock starting at zero, the same exact return
to 5/16, ordinary OZ threshold and earliest bilateral first duration.
At the first decision each member has its original observations. At the
second it has erased the incoming OZ magnitude and stores the pre-OZ
pressure in a cell of sixteen consecutive binary64 grid values. The
post-IL pressure, the first elapsed duration, the later local pressure
and the observed silent vote remain exact. Keep IL dispersion hidden.
Discard the complete first timing menu and transient arithmetic along with
the packet. Only the duration actually executed remains available from that
menu. These choices specify the memory under test.

Set q = 2⁻⁵⁴. Choose the cells centered on 23/64 and 25/64, covering
offsets −8 through +7 in units of q. The cell read by one member reveals
nothing about which cell the other member read beyond what the protocol
and the local record imply. For choosing one preparation to study, use the
first pair in lexicographic order in the product of these two cells for
which at least one local record admits different incoming magnitudes.
For inference the donor chart remains the original represented [0.3, 0.5].
In particular, an alternative just outside the partner's preparation cell
can still be consistent with the observing member's record.

Prospective rounded arithmetic gives the first corner (−8, −8). It should
pick first duration `0x1.5b9993d594278p-1` and traverse the silent vote.
For the member starting at 25/64 − 8q, compare two possible partners at
23/64 − 9q and 23/64 − 5q. Predict that the two partners send different
magnitudes, that the observing member sees the same surviving evidence,
and that the exact second-duration menus of those two histories are
disjoint. Hold even the observer's exact pre-OZ pressure fixed in this
comparison. Swapping roles must preserve the obstruction. Use the known
cell centers as a separate control for the previous successful trajectory.
This determination concerns guaranteed exact action with the stated
record. Each individual history may admit a return.

### A pressure crossing and the second closing Resonance

Use the original cell centers and one fresh A-low, B-high preparation.
Reacquire both durations from each member's retained evidence. Compare
the established bare second closing Resonance (RA) with the existing
[RA completion that offers a pressure vote](../src/tnfr/operators/dissonance_selection.py).
The previous [bare trajectory](#initially-unequal-silent-return) is a
matched historical control. Bind it by digest and compare its state and
clock before attributing a difference to the choice of completion.

Predict that the last Coherence (IL) before the second Emission (AL) takes
both pressures below 0.4 while their EPI is 5/32, below the configured
0.2 floor for Dissonance (OZ). AL holds both pressures and takes both forms
above that floor. Closing RA pools them to 5/16 at the same pressures.
The bare stage returns after recording RA. With the vote explicitly bound
to the same completion, both members should request OZ and the grammar
should admit one joint OZ, sending one positive addressed contribution
per member. Predict pressures 0.5562121526657959 and 0.5737902776657959
after settlement, one unit of U2 debt per member and unchanged terminal
clock. The trial stops there.

There is also an exact constraint on using a different native initiator.
On the recorded second held AL of the bare control, the affine times to
the configured signed floor are (floor − 5/32)/(p/2). Using the represented
floor and pressures gives 788129934789837/3030340870901836 for A and
788129934789837/3188670545301580 for B. B reaches it first. Neither
reduced denominator is a power of two. The [exact floor-crossing dispatcher](../src/tnfr/operators/dissonance_selection.py)
requires an exactly representable elapsed duration for that hit. Starting
it after the pooled return also fails its below-floor entry condition.
This arithmetic checks that particular dispatcher on the retained path.
The scheduled second AL used its full selected duration.

Freeze both computations and the prior bare-control digest after independent
review. Evaluate the graph-free memory comparison first, then at most one
fresh native graph, two joint ALs, three RAs and two OZs, including the
whole prefix. Stop on the first failed prediction. No third AL, added RA
or further suffix is part of the comparison.

### What the coarse record guarantees

The graph-free calculation recovered five connected local views and nine
distinct initial pairs for the original centers. Following every possible
partner view gave exactly one duration common to the entire component,
`0x1.cf776fc770344p-1`. A member with either role can certify this choice.
Each view in this component still identified its incoming magnitude.

At the corner, the lower-pressure member had eight compatible histories
and one incoming magnitude. The higher-pressure member had ten histories
and two incoming magnitudes. The table gives three reachable histories
with **the same surviving record at the higher-pressure member**, whose
own initial pressure in each row was 25/64 − 8q. Let
W = `0x1.cf776fc77034ap-1` and u = 2⁻⁵³.

| Peer's initial pressure | Magnitude received at first OZ, later erased | All exact second durations for that true pair |
| --- | --- | --- |
| 23/64 − 9q | `0x1.d48d59dd21034p-4` | W + 2u, W + 4u |
| 23/64 − 8q | `0x1.d48d59dd21034p-4` | W, W + 2u |
| 23/64 − 5q | `0x1.d48d59dd21038p-4` | W |

The first and last rows have disjoint menus. The same member must give
the same proposal in both, so it cannot guarantee an exact return on
that record. All three initial pairs do permit a second return when
their state is known. The first duration and the member's exact initial
pressure already agree across the two conflicting histories. Consequently
the impossibility persists with exact pressure memory if the first packet
and full first menu are discarded. Exchanging node labels gives the same
argument. These are finite arithmetic results under the native operator
law. [Graph-free comparison](../tests/operators/test_coarse_directed_return.py).

### Where the next request comes from

The fresh graph reproduced the bare control's first receipts, pressures,
both AL timings and endpoints, word through the second closing RA, pooled
forms and clock. The native stages separated three events:

| Boundary | Local pressures (A, B) | Signed EPI and occurrence |
| --- | --- | --- |
| Last UM → IL | (0.6728708415, 0.7080270915) → (0.3364354207, 0.3540135457) | Both pressures crossed the request threshold. Both forms were 5/32 after IL and still below the OZ floor. |
| End of the second AL | (0.3364354207, 0.3540135457) | Both forms exceeded the floor, reaching 0.3085220347 and 0.3164779653. |
| Second closing RA | Same pressures before the vote | The bare control pooled both forms to 5/16 and returned. In the compound call that same fresh RA opened a vote. Both members requested and the grammar admitted one joint OZ. |

At the same native time 1.5841141823931852, A received 0.11268601145004187
from B and B received 0.10709072048196738 from A. After OZ their pressures
were 0.5562121526657959 and 0.5737902776657959. Both forms still equalled
5/16. The grammar recorded one outstanding U2 stabilization obligation
at each member. No subsequent resolver was dispatched in this test.
The prepared bare stage has no hook that consumes the earlier crossing.
The opt-in composite calls the vote once after RA. The substrate supplies
the changes in pressure and form, while this execution policy supplies
the occasion to request an action. [Native comparison](../tests/operators/test_post_return_opportunity.py).

All four checks passed. The single fresh native trajectory used two joint
ALs, three RAs and two OZs. IL issued two pressure advisories against
the configured 0.800 bound. Numeric records are in
`artifacts/coarse-memory-and-next-opportunity-20261130/result.xml`.
The reviewed source overlay has SHA-256
`dd27bfa52c4d1733199f51f78ea98eb2ae4872fdb7dbfa8fe637a90334c6f0de`.

<a id="retained-il-pressure-crossing"></a>
## Can a member use a pressure crossing once at a later Resonance?

The [previous terminal comparison](#coarse-receipt-and-next-opportunity)
identified a downward pressure crossing at Coherence (IL) while the form
was still below the Dissonance (OZ) floor. The IL stage's ordinary
`IL_dnfr_reductions` trace contains the target and both signed pressures.
The existing level-based dispatcher reads pressure after Resonance (RA).
A pressure reading describes the level now. The trace alone gives no
member a pending action or a record of successful consumption.

### Prospective distinction between a fresh crossing and a spent one

Test a supplied, opt-in [occurrence rule](../src/tnfr/operators/pressure_crossing.py)
on the same strict, aligned unit edge. A committed IL that takes a node
from p ≥ 0.4 to 0 < p < 0.4 arms that node with its IL operator-step
number. Installing the rule while pressure is low does not create a source.
An admitted ordinary joint RA consults the local records. A positive
below-floor EPI defers the pending request. With eligible forms and a live
request, one strict joint OZ commits and consumes its source. A subsequent
low-to-low IL preserves a still-pending event along the admitted history.
A spent member needs a new crossing to make another request.

Use the [native comparison](../tests/operators/test_crossing_retention.py)
with three fresh graphs. Keep the supplied threshold, topology, operator
factors and per-member histories explicit. Use ordinary stage calls after
enrollment, with no level-vote call at the test boundary.

* **Original unequal pair.** Reacquire its first held emission and install
  the rule before the later IL crossing. The silent RA should not dispatch
  OZ. NUL and UM prepare the two higher pressures, then IL should arm both
  members. The two previously verified timings should still be selected.
  The next bare RA should pool the forms to 5/16 and execute one joint OZ
  at native time 1.5841141823931852. Compare pressure and receipts with the
  [previous explicit vote](#coarse-receipt-and-next-opportunity).
* **Genuine prior use.** On a second aligned symmetric edge, IL takes
  both pressures from 7/16 to x = 7/32. At EPI = 5/32 the first ordinary
  RA should defer OZ. One held AL of duration 1/2 at capacity 1/2
  raises both forms to 27/128. At the next RA, OZ should spend both
  requests. With default deterministic gain g, each node then has
  y = fsum(round(gx), round(gx) − x) = 0.35801057520540847, still
  below 0.4. Another standard IL resolves the outstanding OZ and halves y
  without creating a downward threshold crossing.
* **Matched fresh use.** On a third edge, prepare the same EPI, clock and
  capacity as after the spent arm's OZ. A genuine IL takes 2y to y,
  producing a fresh request. A further standard IL takes y to y/2 and
  must preserve the request. The two arms now have the same pressure
  (0.17900528760270423), EPI, capacity, phase, time and immediate grammar
  context including zero U2 debt. Their earlier histories differ. On an
  ordinary RA, predict one joint OZ only in the fresh arm. Check that the
  spent arm would satisfy ordinary OZ admission if it had a fresh request.

Freeze the protocol and inspected source before the native comparison.
Allow three fresh starts, three joint ALs, seven RAs and four OZs in total.
Stop each arm at its designated RA completion, including any OZ it actually
dispatches. Stop the evaluation on the first failed prediction. Separate
implementation contracts cover default behavior, failure isolation and
the two commit boundaries. The guard, the rule and the enclosing operator
opportunities are premises of this experiment.

### A prior IL crossing changes action at the same current pressure

Both predictions passed in the frozen engine run. On the original unequal
edge, IL step 11 armed both members at pressures 0.33643542073378674 and
0.35401354573378674. The records survived the second held AL. The ordinary
closing RA pooled EPI to 5/16 at native time 1.5841141823931852. Its
installed rule dispatched one joint OZ. A received 0.11268601145004187
from B and B received 0.10709072048196738 from A. Each member recorded
step 11 as spent and had no pending source. The pooled form, clock,
receipts and settled pressures matched the previous explicit vote.

In the symmetric comparison, one RA deferred a genuine pending crossing
at EPI 5/32. After AL raised both forms to 27/128, the next RA consumed
that same crossing and dispatched OZ. Both pressures stayed below the
request threshold even after this dispatch. At the final probe both arms
had EPI 0.2109375, pressure 0.17900528760270423, capacity 1, phase 0,
native clock 0.5, latest glyph IL and zero U2 debt. Their earlier words
and their local crossing records differed.

| Local record before the same ordinary RA | Committed response | Pressure afterwards |
| --- | --- | --- |
| Crossing at IL step 2 still pending in both members | One joint OZ. Each member received 0.05697915272311352 from its peer. | 0.29296359304893127 |
| Crossing at IL step 2 already spent in both members | RA ended with no new request or receipt. Both targets passed the separate OZ precondition and incremental grammar checks. | 0.17900528760270423 |

The current pressure and the other matched quantities cannot by themselves
predict both outcomes. The committed IL supplies a local memory of a
transition. A successful OZ spends that transition once. Each subsequent
RA in this experiment was part of the prepared word. The experiment
therefore establishes conditional memory and selection of OZ at an existing
opportunity. Formation of the rule and initiation of RA remain open.

The native comparison used three graphs, three joint ALs, seven RAs and
four OZs. Six pressure advisories and two consecutive-Coherence advisories
were reported. Source contracts separately checked that a failed IL left
no new pending record and that a failed second OZ target restored its
requests and pressure writes while preserving the preceding RA.
Per-member records are in `artifacts/retained-il-crossing-20261130/result.xml`.
The pre-run source archive has SHA-256
`3d6219d1442c698920b358f3c9acc9180accfbdedc5511c6aa9b7ab75cb9840c`.

<a id="recovered-pair-external-contact"></a>
## Which member receives an external form signal at the recovered pair?

### Prediction for one Resonance opportunity

Use the [second silent return](#initially-unequal-silent-return) as the
preparation. After its bare closing Resonance (RA), both forms are x = 5/16
at native time 1.5841141823931852. Internal pressures still differ. Make a
second preparation by interchanging both initial forms and pressures so the
members exchange roles throughout the preparation. Branch each recovered
graph into four cases. Attach one aligned external NFR of the same form kind
by one unit edge to either the lower- or higher-pressure member. Its initial
form is x + d, with d = 0 in the control and d = 1/16 in the signal case.
Its capacity is 1/2 and its pressure is zero. The signed form offset and the
contact are supplied boundary conditions.

At this clock, supply one registered two-target RA on the pair with its
existing grammar, strict admission, unit internal edge and mix factor 1/2.
The two targets read the same pre-action snapshot. Reverse their visit order
in the relabeled preparation. The exterior only supplies an input at this
opportunity. There is no flow interval or pressure refresh during the probe.
The [shared form calculation](../src/tnfr/operators/_neighbor_epi_kernel.py)
predicts that the contact reads the neighbor mean x + d/2 and reaches
x + d/4. Its peer still reads x and stays at x. Thus the equal-weight pair
mean should be x + d/8 whichever member receives the signal. Every operation
in these three means is exact in binary64 for the chosen inputs. Unequal
pressures could distinguish the contacts if admission or execution uses them
differently. Check the actual operator, member histories, pressure and clock
alongside the two forms and their mean.

Freeze the reviewed protocol and evaluator before executing. Allow two pair
preparations through the second return and eight single-stage contact probes,
including the two zero-input controls per preparation. End each branch at
the RA commit. Stop at the first failed check and retain the response. A
failure of admission makes the numerical RA prediction unavailable there.
This comparison measures the effect of a prepared contact on one admitted
response. Acquisition of the support and initiation of RA are separate claims.

### Observed form at the two contacts

All eight probes committed one RA on each member, taking both histories from
step 13 to step 14 at the same native time. Each had entered with EPI 5/16.
The lower and higher internal pressures were 0.33643542073378674 and
0.35401354573378674. They retained those values during the probe. The
external NFR did not execute an operator. Four Coherence pressure advisories
occurred while rebuilding the two preparations, before the contact probes.

| Exterior input d | Contacted member EPI | Other member EPI | Pair mean EPI | Change from matched control |
| --- | --- | --- | --- | --- |
| 0 | 5/16 | 5/16 | 5/16 | 0 |
| 1/16 | 21/64 | 5/16 | 41/128 | 1/128 |

These exact stored values held at both contacts in both orientations. The
point of entry determines which member changes. Given the common initial
form, boundary input, support and admitted mixing law, the two member
pressures are unnecessary for predicting this immediate mean. Pressure can
still affect RA admission outside these preparations. The experiment leaves
open whether the exterior can distinguish the contacts through a later
pressure-sensitive signal or whether either geometry is acquired.

The [evaluator](../tests/operators/test_recovered_pair_contact.py) checks the
ordered member forms as well as the mean. The local record is
`artifacts/recovered-pair-contact-20261130/result.xml`, SHA-256
`b7016d65d4cd07530921b3ce86e5aef2552491c1117ac30ba6efcd8b18c0524a`.
The pre-run `source-overlay.zip` in the same directory has SHA-256
`597b0850f6ece916914fb9ea550c112602db02a42c2e5096df1729bf9077b3dc`.

<a id="contrast-at-a-recovered-pair-contact"></a>
### Which part of the pair's response survives an internal form perturbation?

At the contact snapshot above, let the contacted member hold form
`M+s`, its partner `M-s`, and the exterior `M+d`. This is an
analytical perturbation of the recovered pair. Keep the unit edges,
aligned phases, common form kind and the same admitted two-target RA
with mix 1/2. Both targets read the old forms. The exterior is passive.
Assume admissible, unclipped blends in both signal and control.

The contact reads the average of its partner and the exterior. Its own
new form is therefore `(M+s)/2 + ((M-s)+(M+d))/4 = M+(s+d)/4`.
The partner reads only the contact and reaches `((M-s)+(M+s))/2=M`.
Consequently the **absolute mean after RA** is `M+(s+d)/8`.
If only `|s|<=S` is known, that mean lies within `S/8` of the
equal-form prediction. With the same mean, absolute spread and exterior
input, exchanging which member carries the excess separates the means by
`|s|/4`. For `M=5/16`, `d=1/16` and `s=+1/128` or `-1/128`,
the means are 329/1024 and 327/1024. The indicated averages and blends
are exactly representable for these examples.

The **change against a matched zero-input control** is exactly `d/8`
in real arithmetic throughout this domain: the unknown `s/8` cancels
when each preparation is compared with its own control. Thus the gain
of this one response is a property of the pair and its contact law even
when its absolute endpoint needs an internal coordinate. The recorded
engine probes cover `s=0`; the perturbed cases follow from the operator
row. Acquisition of the imbalances or of the occasion for RA is open.

<a id="recovered-pair-outgoing-contact"></a>
## Can the exterior distinguish the pair's contacts by outgoing Dissonance?

### Prediction at a fixed boundary input

Start at the same [second return and external contact](#recovered-pair-external-contact).
Rebuild the original and relabeled pairs to step 13. Supply a single aligned
exterior with EPI 3/8, capacity 1/2 and zero pressure. Make four branches
per preparation by varying the contacted pressure role and whether the next
Dissonance (OZ) propagates. In all branches the unit edge, exterior input,
native clock and operator opportunities agree. Supply the same exact joint
Resonance (RA) as before and then one registered two-target OZ with strict
admission, deterministic gain and phase-weighted propagation. The exterior
is a recipient. The pair-only voting dispatcher has a different support
domain. This experiment supplies both opportunities on the three-node graph.

Consider two predictions. A description retaining just the pair's mean EPI
41/128 and the unordered internal pressures sees identical boundary inputs
at both contacts. The [native OZ stage](../src/tnfr/operators/_dissonance_stage_kernel.py)
instead uses the stage-entry pressure p of the member incident to the
external edge. With the recovered configuration its binary64 local increment
is m = abs(round64(g p) - p), with g = 1.3183098861837907. All phases are
zero. Each eligible unit edge carries the full m and both candidate values
exceed the existing propagation floor of 0.05.

Predict a single new exterior receipt of 0.10709072048196738 at the lower
contact or 0.11268601145004187 at the higher contact, with the same value
written to the exterior pressure. Classify on magnitude alone, keeping the
recorded source identity for checking delivery. With propagation disabled,
predict zero exterior pressure and no receipt, while OZ still executes on
both members. The switch suppresses all propagation, including exchange
inside the pair. Both local proposals read their common pre-action snapshot.

Freeze the reviewed evaluator and protocol before the reserved observations.
Allow two fresh second-return preparations and eight matched branches, each
ending with one RA and one OZ after attachment. Reverse the member roles
and probe target order in the second preparation. Keep member EPI, pressure,
grammar, exterior receipt and operator clock alongside the comparisons.
Stop at the first failed check. An admission failure leaves the corresponding
measurement unavailable. This endpoint tests distinguishability in the
exterior's state. A later action consuming that state is a separate claim.

### Observed pressure at the exterior

All eight probes reached the scheduled OZ. In each transmitted case the
exterior recorded exactly one new receipt from its sole neighbor. The
receipt magnitude and the new stored exterior pressure agreed exactly.

| Contact role | Exterior pressure, propagation enabled | Exterior pressure, propagation withheld |
| --- | --- | --- |
| Lower internal pressure | 0.10709072048196738 | 0 |
| Higher internal pressure | 0.11268601145004187 | 0 |

Both orientations gave the same results by role. The four withheld cases
had empty exterior inboxes even though both members committed OZ. The
exterior EPI stayed at 3/8 and its grammar did not advance. Pair mean EPI
stayed at 41/128 and both members reached step 15 at time 1.5841141823931852.
Four Coherence pressure advisories occurred during preparation.

The two active contacts differ by 0.0055952909680744845 at the exterior.
Their identical mean EPI and unordered pressure pair cannot predict both
addressed magnitudes without the association between contact and pressure.
That association and the declared transfer law suffice for this readout.
The local OZ gain accounts for the difference before the exterior acts. Another
[three-node study](NATIVE_OPERATOR_DYNAMICS.md#native-receiver-choice-after-dissonance)
tested choice with a transmission present or absent; here the behavioral
distinction of interest is between two delivered signals.

The [evaluator](../tests/operators/test_recovered_pair_outgoing_contact.py)
checks both addressed records and actual writes. The local result
`artifacts/recovered-pair-outgoing-contact-20261130/result.xml` has SHA-256
`cc31ab391d9f2aab17a52611a186bf8ce0b894f91caf259893b86c3a5de15412`.
The pre-run source archive in the same directory has SHA-256
`249b2352297e9f0aab6ebb5550d64c803721827b92d45cb7163f1a83881d21cf`.

<a id="recovered-pair-exterior-visit"></a>
## Does the exterior choose a different action at the two active contacts?

### Predictions for the next ordinary visit

Use the [two transmitted OZ signals](#recovered-pair-outgoing-contact).
Rebuild the original and mirrored second returns. On separate branches
attach the same exterior to the low- or high-pressure member. Supply the same
joint RA followed by joint OZ with propagation enabled in every case. Stop
there to make two independent copies for a single native all-node selector
visit at that same clock. Keep histories, lag counters, thresholds, seed and
graph insertion order (A, B, exterior) as inherited. The ordinary
batch prepares the candidates, then dispatches sequentially. Record the
returned prefix if an earlier action blocks the exterior.

In the first copy, leave the selector inputs as inherited. The exterior has
no stored Sense Index (Si). The [native reader](../src/tnfr/dynamics/selectors.py)
supplies 0.5 for that missing value, exactly the upper cutoff for Coherence
(IL). Predict IL at both contacts. In the second copy, make one
[fresh Si measurement](../src/tnfr/metrics/sense_index.py) on all three nodes,
as in the [earlier receiver-choice experiment](NATIVE_OPERATOR_DYNAMICS.md#native-receiver-choice-after-dissonance).
Only the index observation differs between the two copies at visit entry.

The pre-visit maximum pressure is 0.5737902776657959 at both contacts.
The two normalized exterior pressures are about 0.18664 and 0.19639.
Both exceed the configured 0.133 cutoff. The measured index uses relative
capacity 1/4 and zero phase dispersion, giving about 0.42021 and 0.41964.
Both readings fall between 0.25 and 0.5. Predict Transition (NAV) for both
measured inputs. The two member visits precede the exterior, so check the
live grammar decision and returned action separately from the base proposal.
IL should halve exterior pressure. NAV should move it toward capacity 1/2
with mixing fraction 1/2 and the same seeded jitter at the exterior in both
contacts. Both rules should therefore retain half the incoming pressure
difference, up to binary64 rounding, despite agreeing on the action.

Freeze the protocol and evaluator before running. Allow two second-return
preparations, four active RA and OZ contact branches, and eight visits of
at most three dispatches each. Stop at the first failed contract, keeping the
observed prefix. The budget ends at the first visit and includes no parameter
search or adjustment of thresholds.

### Observed exterior action and pressure

All eight visits completed in A, B, exterior order at native time
1.5841141823931852. Both members executed IL first. The exterior's default
selector proposed the glyphs below, its live grammar admitted them and
the direct dispatch returned them. Its waiting counts advanced to one.
The result was identical by role after interchanging the preparations.

| Exterior index at the visit | Lower contact: Si, action, exit pressure | Higher contact: Si, action, exit pressure |
| --- | --- | --- |
| Absent; selector uses its baseline | 0.5, IL, 0.05354536024098369 | 0.5, IL, 0.056343005725020934 |
| Measured once after OZ | 0.42020887848058047, NAV, 0.3255767568012805 | 0.4196403729064226, NAV, 0.3283744022853178 |

Within each observation procedure the contact changed the exterior's exit
pressure by about 0.00279765. Both inputs stayed in one decision band.
Measuring the index changed the actual operator at both ports. The exterior's
EPI stayed at 3/8 in all cases. The contact can therefore be distinguished
by this final pressure while the first returned glyph alone carries no such
distinction. These results concern one supplied visit at fixed thresholds
and seed. The first outgoing receipt already followed from the bordering
member's pressure; a claim that both members are necessary for external
behavior requires a separate intervention on the partner's contribution.

The [test and decision traces](../tests/operators/test_recovered_pair_exterior_visit.py)
cover the four active contact branches. The two preparations issued four IL
pressure advisories. Local record `artifacts/recovered-pair-exterior-visit-20261130/result.xml`
has SHA-256 `9010be360127a184963b239bf3d2fbf31a29154ca20125f40f32ea31334a6971`.
The pre-run source archive in that directory has SHA-256
`06d183491c5f565882c3947334bee67ae4e63d1eadb1160b5c50ccca8fe2ff23`.

<a id="recovered-pair-partner-relay"></a>
## Can an exterior receipt reveal what the sender received from its partner?

### Matched first receipt and prediction

Rebuild the [transmitted first receipt](#recovered-pair-outgoing-contact)
at each contact of the original and mirrored recovered pair. Call the
member touching the exterior the sender. Its partner has exactly one
neighbor, the sender. The exterior has exactly one neighbor, also the
sender. Keep the native clock fixed after the first receipt. Supply one
joint Coherence (IL) to the members with zero phase-locking coefficient.
It halves each pressure and resolves the preceding OZ in each member's
grammar. Clone this shared state,
including all three inboxes and operator histories.

Supply the same Dissonance (OZ) opportunity to the partner in both copies.
Enable network propagation in one copy and withhold it for that dispatch
in the other. The partner still executes its local OZ in both. Its single
edge makes partner-to-sender delivery the only transmission affected.
Then give the sender one OZ with propagation enabled in both copies. Stop
at that commit, before any exterior operator. The primary observable is
the **second addressed magnitude** at the exterior. Check the accumulated
exterior pressure separately. All three supplied stages require the exact
operator and live grammar admission. No selector or population statistic
chooses these opportunities.

Write `s` and `p` for the sender and partner pressures after IL. The
two aligned unit edges have phase and coupling weights of one. For this
positive-pressure preparation, the engine's binary64 local OZ increment
is `m(x) = g*x - x`, with the canonical gain `g = 1.3183098861837907`.
With the internal delivery withheld, predict `m(s)` at the exterior.
With it delivered, predict `m(fsum((s, m(p))))`, where `fsum` is the
engine's summation on receipt. All predicted transmissions exceed the
0.05 propagation floor. The prepared contact determines the predictions
below, with the same values after exchanging node labels.

| Sender's initial pressure rank | First exterior receipt | Internal delivery if enabled | Second receipt, withheld | Second receipt, delivered |
| --- | ---: | ---: | ---: | ---: |
| Lower | 0.10709072048196738 | 0.09132155898858257 | 0.08852391350454536 | 0.11759246855232741 |
| Higher | 0.11268601145004187 | 0.08852391350454536 | 0.09132155898858257 | 0.11949959582075814 |

Require binary64 agreement with the transfer law for each addressed
receipt and actual write. Between the two exterior receipts, check that
only the sender can receive from the partner and that the exterior keeps
its original receipt, pressure and grammar. Agreement of both second
receipts across arms would support an explanation using only the common
first history. A difference matching the predictions would identify the
partner's contribution under this schedule. A different write, missed
admission or additional exterior input leaves that attribution open.

Freeze the evaluator and protocol before execution. Allow two recovered
preparations, four first-contact branches with their joint IL, and eight
continuations of two single-member OZ stages each. Use the inherited
seed 83. Stop at the first failed contract and retain the observed prefix.

### Observed second receipt

All eight continuations completed. Each second receipt matched the predicted
binary64 value in the table exactly. Internal delivery raised the second
magnitude by 0.029068555047782052 at the lower-pressure contact and
0.028178036832175568 at the higher-pressure contact. Exchanging the two
node labels preserved both contrasts. The respective final exterior
pressures were 0.19561463398651274 and 0.2246831890342948 at the lower
contact (withheld, delivered), and 0.20400757043862444 and 0.2321856072708
at the higher one. Throughout the continuations the clock stayed at
1.5841141823931852. Each member finished at operator step 17. The exterior
recorded two messages from the sender and stayed at step zero. The prior
pair preparation issued four IL pressure advisories.

In this episode the only path from the partner to the exterior runs
through the sender's pressure. The sender's first exterior receipt alone
cannot predict its second across the matched arms. Its pressure immediately
before the second OZ **does** suffice, together with the fixed transfer law.
Thus the comparison identifies which internal delivery altered the output
under intervention. Inferring a unique hidden organization from an exterior
trace, and explaining how the members choose these actions, remain open.

The [evaluator](../tests/operators/test_recovered_pair_partner_relay.py)
checks grammar, each local pressure update and all three addressed inboxes.
The local record `artifacts/recovered-pair-partner-relay-20261130/result.xml`
has SHA-256 `a4c2e877a2da6cffb868a9a7414bb02198c1c69168923f80b242d5ac1e90a431`.
The pre-run source archive in the same directory has SHA-256
`958a179fc114700af20427565015b36fc719e880867b372ff7cac52dc0fa35d4`.

<a id="recovered-pair-ordinary-relay"></a>
## Can two ordinary visits produce the partner's relay?

Start immediately after joint Coherence (IL) in the
[matched first-receipt study](#recovered-pair-partner-relay). The exterior
has one receipt. During two consecutive all-node visits, let the default
selector choose every glyph. Measure the Sense Index (Si) once over the
whole graph before each visit. Retain the inherited seed 83, thresholds,
canonical grammar in raise mode, insertion order A, B, exterior and
structural time 1.5841141823931852. Each visit prepares its proposals from
one population snapshot and dispatches them in order against live state.
Supply no flow, pressure refresh or operator between visits.

### Predictions and observation

Let `r` be capacity divided by the population maximum and `d` absolute
pressure divided by its population maximum. With aligned phases the fresh
index is `alpha*r + beta + gamma*(1-d)`. Both members have the maximum
capacity of 2. Their index is therefore at least `alpha+beta`, about
0.94170, above the IL cutoff of 0.5. Even with other phases, the bound
`Si >= alpha*r` holds for nonnegative normalized weights. It applies
node by node on this heterogeneous graph, extending the
[uniform-capacity argument](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#uniform-capacity-and-default-selector-reachability).
Changing phase or pressure alone cannot make these two maximum-capacity
members request Dissonance (OZ) under this selector.

The exterior has relative capacity 1/4. Its index lies between 0.37 and
0.44 for any normalized pressure while phases and capacities are retained.
Its first pressure ratios at the lower and higher contact are about 0.3733
and 0.3928, both above 0.133. Predict Transition (NAV) there. Each member's
IL halves its pressure. Exterior NAV moves pressure halfway toward 1/2
with jitter bounded by 1/(8*pi). Even at the lower jitter limit the
exterior then exceeds 0.26, while neither member exceeds 0.144. Thus the
exterior becomes the pressure maximum for the second snapshot. Its ratio
is one and it again requests NAV. Direct IL and NAV preserve capacity
and phase here. The waiting counts reach one and then two, below the
configured AL and EN limits of five and three. Predict that live grammar
admits both rounds of IL, IL, NAV in each contact and relabeling.

Count a new relay only when a fresh partner-to-sender receipt precedes a
fresh sender-to-exterior receipt. Exclude the inherited inbox prefixes.
Expect zero new addressed receipts. Two separate facts bear on this
prediction. The first missing event should be the partner's OZ request.
In addition, the [ordinary direct OZ](NATIVE_OPERATOR_DYNAMICS.md#native-receiver-choice-after-dissonance)
writes its source pressure locally. The earlier [matched dispatch study](STRUCTURAL_OPERATORS.md#selected-dissonance-receiver-action)
shows where a strict propagating stage can deliver a receipt. The visit
trace tests which choices actually occur in the recovered pair.

Freeze source, protocol and evaluator. Allow two mirror-related recoveries,
four contact preparations through joint IL and two visits on each
preparation (at most 24 dispatches). Use binary64. Compare actual
normalized inputs to the formula, cutoff bands and lag counters, and
record actual dispatch, grammar, clock and inbox additions. A rejected
or interrupted visit retains its prefix. Stop at the first mismatch.

### Observed decisions and absence of delivery

All four preparations completed two visits each. Both members requested
and executed IL at both visits (16 decisions). The exterior requested and
executed NAV at both visits (8 decisions). All 24 requests passed live
grammar. No lag override occurred. No node acquired a new addressed OZ
receipt. The two contacts and their label-swapped copies agreed by role.

| Exterior contact | Exterior Si, first visit | Pressure after first NAV | Exterior Si, second visit | Pressure after second NAV |
| --- | ---: | ---: | ---: | ---: |
| Lower-pressure member | 0.40932800 | 0.32557676 | 0.37279020 | 0.40237820 |
| Higher-pressure member | 0.40819099 | 0.32837440 | 0.37279020 | 0.40377703 |

The first missing action was the partner's OZ request. Its measured index
already put it in the IL band at selection. The receiver's pressure change
came from its own NAV acting on the stored first signal. In particular, a
change in exterior pressure alone would have misidentified a new arrival.
The model clock was constant. Four pressure advisories arose during the
prior IL preparation. This resolves occurrence for the two declared visits.
The [scheduled relay](#recovered-pair-partner-relay) remains a demonstrated
capacity of the same starting state under a different action schedule.

The [evaluator](../tests/operators/test_recovered_pair_ordinary_relay.py)
records the decision inputs, ordered dispatches and inboxes.
The local record `artifacts/recovered-pair-ordinary-relay-20261130/result.xml`
has SHA-256 `07927ac4093f8790cb8c964d9494a0415ad3e7704e2e3d435306e2e1cd134a84`.
The pre-run source archive in the same directory has SHA-256
`bfe0b80eb1f5d7382c0716255fa74af499e0859ce4933e292c58d714b4c554ab`.

<a id="selected-dissonance-dispatch-slot"></a>
## When can one selected Dissonance change both a source and its neighbor?

The [pair's ordinary visits](#recovered-pair-ordinary-relay) never requested
Dissonance (OZ). Use the [triangle that selects OZ](STRUCTURAL_OPERATORS.md#source-selected-dissonance-offer)
to distinguish a request, one local action and an addressed delivery.
The earlier triangle offer executed a stage before a visit. Here the
comparison occupies the source's own dispatch slot inside that visit.

### Local agreement and the limit set by history

Consider a single source on a loop-free graph with a positive pressure
`p > 1e-9`, noise off, canonical handlers, the same resolved gain `g`
and history window, and no pressure refresh. The [stage proposal](../src/tnfr/operators/dissonance.py)
applies the registered local OZ to isolated node storage. The
[ordinary glyph](../src/tnfr/operators/__init__.py) applies the same map
to the live source. If both admit the action and the stage commits, the
local pressure is `g*p` in both. With no incoming self-contribution,
network reduction preserves that source value. Each route appends OZ
once, increments the operator step and U2 debt by one, and retains the
source's EPI, capacity and phase. Stage telemetry and neighbor states
are additional outputs. This is equality of specified local observations.

Strict stage admission includes a separate [five-glyph history check](../src/tnfr/operators/preconditions/dissonance.py).
A recent OZ requires a subsequent IL, THOL or NUL within that window.
The ordinary visit still applies its live grammar gate, but its direct
OZ can execute with a recent unresolved OZ. The two realizations
therefore have different domains. The strict stage would double-count
an action if appended after a successful ordinary OZ and also admitted;
it has to occupy the same slot to realize that one decision.

The [ordinary visit](../src/tnfr/dynamics/selectors.py) increments the
whole population's waiting counts and prepares proposals before dispatch.
At a successful OZ slot, the stage owns the sole history write and the
visit retains its usual lag bookkeeping. Earlier actions remain committed.
Later nodes keep their prepared requests and read live state when acting.
If the exact stage rejects, its transaction restores graph-owned state to
the slot boundary. That boundary already includes the visit's waiting
updates. Propagating the error stops later dispatches.

### Four cases fixed before evaluation

Use the A, B, C order, unit triangle, seed 43 and fixed model time 1
of the earlier source offer. At the resolved entry A has word AL IL OZ IL,
form 1/4, capacity 1/2 and pressure 1/2. B and C have form 11/32,
capacities 6 and 1, and pressures 0 and 1/32. A and C have phase zero;
B has phase 2*pi/3. Both waiting counters start at zero on all nodes.
For the unresolved entry first commit one genuine propagating OZ from A
using the previous offer. This adds one pre-existing receipt at C.

In each preparation take one fresh population Sense Index measurement
and one ordinary visit. Compare the default direct dispatch with a
test-only dispatch that delegates the already admitted source OZ to one
exact, strict singleton stage, with frequency weighting and the same
history window. Leave all other glyphs on their ordinary path. The
comparison supplies the realization rule; the selector supplies the glyph.

* **Resolved entry.** A's Si is approximately 0.18531 and its relative
  pressure is one. B selects IL. C's relative pressure is 1/16 and it
  selects Resonance (RA). At A's slot predict step 4 to 5, debt 0 to 1
  and pressure 0.6591549430918954 in both cases. B is outside the phase
  gate. The strict realization delivers `(g-1)/4 = 0.07957747154594769`
  to C through its unit edge and 1/2 frequency weight, above the 0.05
  floor. C's prepared RA preserves that updated pressure. The direct
  realization leaves C's pressure at 1/32.
* **Unresolved entry.** A still requests OZ. Its entry pressure
  0.6591549430918954 is below the strict ceiling of 0.8. The ordinary
  route predicts one more OZ, step 6, debt 2 and pressure 0.8689704780049596.
  C's earlier receipt is now in the selection snapshot; its relative
  pressure is about 0.16814, above 0.133. Expect B to execute IL and C
  to execute Transition (NAV). The strict realization should reject A's
  unresolved history. Expect A to stay at step 5 and debt 1, C to retain
  exactly its existing receipt, all waiting counts to read one and both
  later nodes to remain unvisited.

The numerical comparison uses binary64 at `p=1/2`. The resolved case
also has a neighborhood in the declared model. Keeping the other inputs
fixed, `3/8 <= p <= 5/8` keeps A at maximum pressure and below the strict
ceiling, keeps C's entry ratio below 0.133, and keeps the aligned transfer
`(g*p-p)/2` above 0.05 throughout. These margins give the same choices
and a positive receipt under the same admission premises.

Freeze the evaluator and declaration before execution. Allow four triangle
preparations, two prefix stages to obtain the unresolved entries, and one
visit per preparation. Allow at most one strict replacement per experimental
visit. Compare the returned decisions, source projection, receiver pressure
and inbox, local histories, clock and waiting counts. Check the failure
prefix separately from the successful action. Stop on an unexpected result.

### Observed action and delivery in the same visit

All four cases met their prospective criteria. Each row starts a new visit
at time 1. In the two unresolved rows the earlier source offer had already
left one receipt at C. The table counts only additions during the visit.

| A's entry history | Realization | A's exit pressure | A's exit step / U2 debt | New receipts at C | C's returned action |
| --- | --- | ---: | ---: | ---: | --- |
| Resolved | Ordinary direct | 0.65915494 | 5 / 1 | 0 | RA |
| Resolved | Strict propagating | 0.65915494 | 5 / 1 | 1 | RA |
| Unresolved | Ordinary direct | 0.86897048 | 6 / 2 | 0 | NAV |
| Unresolved | Strict propagating | 0.65915494 | 5 / 1 | 0 | Unvisited |

For resolved A, the stage returned one target and one contribution to C.
C's pressure rose from 0.03125 to 0.11082747154594769 **within A's slot**.
B's intervening IL and C's own RA preserved that pressure. In both resolved
arms, the input ratio for C's decision was 0.0625. In the unresolved
direct arm, the previous receipt was already part of the input and C
requested NAV with ratio 0.16813569056478544. The two outcomes separate
when the choice was made from which state was available when it executed.

In the unresolved strict arm the live grammar accepted A's request and the
strict OZ history check rejected execution. The source projection and
inboxes retained their slot-entry values. B and C had prepared IL and
NAV but executed neither. Both waiting counters were one on every node
in all four arms. Thus one selected action can have both local and
relational effects on the common domain. Executing the strict realization
for every ordinary OZ would change which visits complete. The comparison
used a dispatch adapter in the test, and did not establish that a node
chooses between local and propagating realizations.

The [evaluator](../tests/operators/test_selected_dissonance_dispatch_slot.py)
records ordinary decisions and experimental slot entries, returns and failures.
Local record `artifacts/selected-dissonance-dispatch-slot-20261130/result.xml`
has SHA-256 `48df09c843450a2afaa641256675f49fe4e0a82e599d901e78bdc7eb838b4b79`.
The pre-run source archive has SHA-256
`a54f290b1542d76a4ab197a855d29c81d3c973be138aafac8b0c54a2ac81a1e6`.

<a id="dissonance-resonance-dispatch-order"></a>
## Does a neighbor's Resonance change a signal already chosen by its source?

Use the resolved [single-visit triangle](#selected-dissonance-dispatch-slot).
Before any dispatch, A chooses Dissonance (OZ), B chooses Coherence (IL)
and C chooses Resonance (RA). The strict singleton OZ realizes A's choice
inside the visit. Compare the native orders A, B, C and C, B, A. Keep
each node's identity, inputs, ordered neighbors and pending action. B's IL
acts on zero pressure and preserves the phase, form and capacity entering
the two other actions. Reversing this order exchanges which state of C is
available to A while leaving the selection snapshot matched by role.

### Which inputs can make the orders distinguishable?

Let `m` be the positive local pressure increment at A. On an eligible
edge the [propagation rule](../src/tnfr/dynamics/propagation.py)
multiplies it by the edge and phase weights and, in frequency-weighted
mode, by `min(s,v)/max(s,v,1e-10)`, where `s` and `v` are the live
source and receiver capacities. A positive magnitude at or above the
configured floor is delivered. Compare the presence and magnitude of the
addressed receipt, and then the final per-node form, phase, capacity,
pressure and grammar. The receipt may precede or follow the receiver's
own action even when these endpoint observations agree.

For fixed source increment, edge, phase weight and capacities above the
denominator floor, the real-arithmetic weight is unchanged if the receiver
keeps its capacity, or if its two capacities have product `s*s` on
opposite sides of `s`. Both weights then give the same receipt provided
both pass the delivery floor. Two subthreshold magnitudes also give the
same absent receipt. On the aligned triangle RA preserves receiver pressure,
OZ preserves the form and phase RA reads, and C has only A as a
phase-compatible neighbor. Here receipt agreement is sufficient for
agreement of the stated final coordinates. In binary64 the represented
weights, products and threshold comparison determine delivery.

### Matched-order predictions

A starts at capacity 1/2 and pressure 1/2. Its local OZ increment is
0.15915494309189537 in both orders. C starts at capacity 1, phase zero
and pressure 1/32. The [registered RA](../src/tnfr/operators/__init__.py)
reads A's compatible form of 1/4 and raises C's capacity by the factor
`k = 1 + 1/(8*pi)`, giving 1.0397887357729738. It moves C's form from
11/32 to 0.3288292240851348 and keeps its phase aligned with A.
B lies outside A's phase gate. With OZ first, A reads the original
capacity ratio 1/2. With RA first, A reads `(1/2)/k`.

| Strict transport used by A | Expected receipt, OZ first | Expected receipt, RA first |
| --- | ---: | ---: |
| Frequency-weighted | 0.07957747154594769 | 0.07653234624319159 |
| Phase-weighted control | 0.15915494309189537 | 0.15915494309189537 |

The control retains the same preparation and the same active RA. Only
the capacity weight is omitted from transport. All four predictions are
above the 0.05 floor. Expect one fresh receipt at C and none at A or B.
C's exit pressure should equal 1/32 plus its receipt. Within each mode
compare the complete stated projection by role, including operator counts
and waits. Record the individual dispatch entries to distinguish a change
of weight from a changed proposal, source gain, phase gate or second receipt.

Freeze protocol and evaluator before running. Use four fresh resolved
preparations, one per order and transport mode, one fresh population
Sense Index measurement and one all-node visit each. Seed 43, binary64,
held model time 1, live grammar, at most twelve dispatches and four
singleton OZ stages. Stop on the first failed contract and retain the trace.

### Observed effect of the order

All twelve dispatches completed at model time 1. The normalized selector
inputs agreed by role in all four visits. Every visit returned one OZ
on A, one IL on B and one RA on C, with the same local histories and
waiting counts. Each produced exactly one receipt from A to C. All four
receipt magnitudes matched the binary64 predictions in the table.

With frequency weighting, acting first raised C's capacity before A read
it. The signal fell by 0.0030451253027560937, or 3.8266% of the OZ-first
magnitude. C's final pressure was 0.11082747154594769 with OZ first and
0.10778234624319159 with RA first. Only C's pressure and receipt magnitude
differed in the declared endpoint projection. With phase weighting alone,
C's final pressure was 0.19040494309189537 in both orders and the entire
projection agreed, including the positive receipt. In one order C already
had that receipt when executing RA; in the other its inbox was still empty.

C's final EPI was 0.32882922408513476 in every arm, one binary64 spacing
below the auxiliary value printed above. The [blend kernel](../src/tnfr/operators/_neighbor_epi_kernel.py)
evaluates `(1-w)*x + w*y`; the algebraically equivalent `x + w*(y-x)`
produces the preceding prediction. The evaluator used the implemented
blend. This rounding difference is common to all four arms.

For this preparation, the graph and the chosen glyphs alone do not fix
the frequency-weighted endpoint. One also needs the receiver capacity at
the instant of the source action, or an ordering rule that determines it.
The visit order and the propagating OZ realization were supplied. Whether
such an order arises from the NFR dynamics is a separate occurrence question.

The [evaluator](../tests/operators/test_dissonance_resonance_dispatch_order.py)
records the inputs, both sides of each dispatch and the receiver's inbox.
Local record `artifacts/dissonance-resonance-dispatch-order-20261130/result.xml`
has SHA-256 `6a8e77fb70bbf9180abbfa66ee050eabe4187971149b20c179943fbe3e0cb595`.
The pre-run source archive has SHA-256
`51e9319ab0378712ddffbe11500f8684a55ff5a779829ec20d666c3166abcb89`.

<a id="order-dependent-receiver-action"></a>
## Can two delivered signals lead the same receiver to different actions?

### Prediction at the next common opportunity

Start four fresh copies of the [ordered triangle](#dissonance-resonance-dispatch-order).
Set C's initial pressure to `b=5/512` in all four. Use the same initial
words, aligned A and C, unit edges, seed 43, binary64 and native time 1.
Cross two first visit orders (A,B,C and C,B,A) with the strict singleton
OZ transport mode (frequency weighted or phase weighted). All other
selected glyphs use the ordinary registered dispatch. Supply no flow,
new edge, forcing or pressure refresh. The first visit should select and
execute OZ on A, IL on B and RA on C and deliver once from A to C.

Let `P=g/2` be A's exit pressure, with `g=(pi+1)/pi` as represented,
`k=1+1/(8*pi)` C's capacity after RA, and `z` the addressed magnitude.
C should reach pressure `b+z`. A still supplies the population pressure
maximum, B the capacity maximum of 6. At the second population snapshot
C has relative pressure `r=(b+z)/P` and Sense Index
`alpha*k/6 + beta*(2/3) + gamma*(1-r)` with the resolved Si weights.
Within the intermediate Si band, the default selector requests Transition
(NAV) for `r>0.133` and Resonance (RA) otherwise.

| First transport | First acting node | Predicted magnitude at C | Predicted second r | Predicted second action of C |
| --- | --- | ---: | ---: | --- |
| Frequency | A | 0.07957747154594769 | 0.13554187 | NAV |
| Frequency | C | 0.07653234624319159 | 0.13092213 | RA |
| Phase | A or C | 0.15915494309189537 | 0.25626838 | NAV in both |

This distinction has a finite conditional range. Write `z_A>z_C` for
the two frequency-weighted magnitudes. With the same first actions, Si
band and pressure maximum, the strict selector inequality gives
`0.133*P-z_A < b <= 0.133*P-z_C`. Its ideal endpoints are approximately
0.00809014 and 0.01113526. At the lower end both ratios are at or below
threshold; above the upper end both are above. This is algebra on the
declared branch. Actual binary64 boundary cases require the represented
additions, divisions and comparison. Only 5/512 is reserved for execution.

Offer both successors the same next visit in order C,B,A. Preserve their
live nodes, grammar, counters, ordered adjacency and receipt. Refresh Si
once for that population. Record the requested, admitted and completed
action at C, its local word, pressure, EPI and capacity before and after
dispatch. NAV should change pressure at fixed EPI and capacity; RA should
mix EPI again toward A and amplify capacity while retaining pressure.
The lags should reach two without forcing either action. Check the two
phase controls for matching receiver responses. Then B should return IL.
A should request OZ and its strict stage should reject unresolved overload.
Distinguish this failed final dispatch from C's earlier committed action.

Freeze protocol, evaluator and local changes over the recorded Git base
before acquisition. Budget one fail-fast evaluation, four preparations,
two supplied visits per preparation, at most 24 dispatch attempts and
eight strict OZ attempts. Retain the partial trace on any disagreement.
The experiment resolves response at an equal supplied opportunity; it
contains no rule that starts the second visit on receipt.

### Observed actions and the population reference

The four preparations completed the first visit at time 1 with one
delivery each. At the second visit C acted first. These are its recorded
outputs immediately after its own dispatch, before B and A were visited.

| First transport and order | Fresh Si of C | Action returned by C | C pressure after action | C EPI after action | C capacity after action |
| --- | ---: | --- | ---: | ---: | ---: |
| Frequency, A first | 0.303955 | NAV | 0.53885303 | 0.32882922 | 1.03978874 |
| Frequency, C first | 0.304224 | RA | 0.08629797 | 0.31628316 | 1.08116062 |
| Phase, either first | 0.296916 | NAV | 0.57864176 | 0.32882922 | 1.03978874 |

All predicted magnitudes and normalized pressures agreed with the trace.
Before this decision the frequency arms had the same EPI, phases, capacities,
operator histories, debts, waits and ordered neighbors by role. C's inbox
magnitude and pressure differed. Its history advanced from AL IL RA to
AL IL RA NAV or AL IL RA RA. In both phase controls the equal receipts
gave the same observed successor. In all four second visits B completed
IL and A's strict OZ then refused overload. A made no further delivery.
C's recorded change survived the refusal. The 24 attempted dispatches
therefore comprise 20 returns and four expected final refusals.

The pressure reference belongs to the population. For a calculation at
the second observation only, keep each triangle cut and every incident
edge as recorded. Include one isolated member with absolute pressure
0.7 and positive capacity at most 6. Fresh normalization changes C's
frequency-weighted ratios to 0.12763 and 0.12328. Its neighbor phase
term and capacity ratio stay fixed, so both Sense Indices stay inside
the intermediate band and both default proposals are RA. This is an
analytical counterexample to predicting the proposal from an isolated
description of the original component across environments. No fourth
node acted in the experiment. Even a description that retains C's
pressure and all local connections needs the appropriate population
reference (or conditions guaranteeing it) for this selector.

The two orders and second visit were supplied. The
[existing fresh-arrival rule](nodal/OPERATOR_PULSE_CLOSURE.md#fresh-dissonance-receiver-opportunity)
operates inside its own singleton source invocation, names its receiver
and executes only NAV. It cannot reactivate an earlier stored receipt
at this later cut. Selecting a glyph at an offered visit and generating
the opportunity to act have different causal requirements.

The [evaluator](../tests/operators/test_order_dependent_receiver_action.py)
recorded all eight visits in one run. Local record
`artifacts/order-dependent-receiver-action-20261130/result.xml` has SHA-256
`ed2560b1d355786ae580d713ec5598c64a5161934b9b1659e931c24601780995`.
The pre-run source archive has SHA-256
`4e951f205a146947f4c6385d5976242426bda58ff0ecc6e23132b689c98a7afd`.

<a id="batch-arrival-recipient-action"></a>
## Can a completed interaction give its recipient one further action?

### Law and predictions before acquisition

The [preceding experiment](#order-dependent-receiver-action) gave C a
second population visit after an actual signal. Here the caller starts
one native population batch with fresh Si. Each admitted OZ in that batch
runs as an exact, frequency-weighted singleton stage. The opt-in law keeps
only the addressed contributions committed by these stages in this call.
At successful batch completion, count their distinct recipients. If there
is exactly one, take one fresh population reading and offer that recipient
its default choice. Execute NAV or RA on exact live admission; any other
proposal ends the opportunity. With zero or multiple recipients the batch
ends there. A stored receipt supplies no occasion. No second all-node
visit, lag increment, flow interval or recursive dispatch is part of the
closure. The initial visit and this occurrence law are supplied premises.

The native batch retains its sequential commit behavior. Failure during the
batch prevents the closing action, even if an earlier OZ already delivered.
A failure of the separate local transaction preserves the completed batch
and leaves no closing action. Distinguish a selected proposal, a committed
action and an abstention. The caller owns the graph while the law runs.

Use the same unit triangle, active grammar, factors, seed 43, binary64 and
held time 1. Write `b=5/512`, `P=g/2` for A's pressure after OZ, and
`k=1+1/(8*pi)` for C's capacity after its first RA. Preserve ordered
adjacencies. Use each first order once with B at zero pressure and C at b.
A should execute OZ, B IL and C RA. A should deliver once to C, so C alone
should gain a second local action. No recipient or glyph is specified by
the caller. With fresh Si in its middle band and cutoff 0.133, predict:

| Supplied first order | Received increment z | C's closing pressure ratio (b+z)/P | Predicted closing action |
| --- | ---: | ---: | --- |
| A,B,C | 0.07957747154594769 | 0.13554187 | NAV, increasing pressure |
| C,B,A | 0.07653234624319159 | 0.13092213 | RA, mixing EPI and amplifying capacity |

Use two additional matched pairs, one per first order. In both members
of each comparison set B's initial pressure to 3/4. In the fresh arm C
starts at b with an empty inbox. In the silent arm disable transmission,
preload C at the represented `b+z` and give it a detached copy of the
already spent receipt from the corresponding primary run. The silent
arm still executes its source OZ locally. B supplies the initial pressure
maximum: even the preloaded C has ratio below 0.12. Both first selectors
should therefore still request RA on C, OZ on A and IL on B. B's IL leaves
3/8, below A's new maximum P. The cut between the batch and any reaction
should now match by role in EPI, kind, capacity, phase, pressure, stored
inbox, consumed grammar, waits and time. Its earlier Si readings may differ.
This construction avoids assigning pressure or fabricating a delivery
during execution. Predict the same closing actions as above in the fresh
arms, and no additional action in either silent arm.

Read the returned records and stored receipts again; the live state, words,
waits and time should stay fixed. Check the actual local effect and the
absence of extra turns by the other two members. Compare actual first
batch decisions and fresh selection inputs, using the specified formulas
and the [operator contract](../docs/contracts/OPERATOR_EVENTS.md#batch-arrival-recipient-action).
Freeze source, evaluator and protocol before running. One fail-fast
scientific evaluation, six fresh preparations, at most six population
batches, eighteen primary dispatches and four closing actions. Retain
partial observations on any mismatch. Check rejection and ambiguity in
separate implementation controls.

### Fresh delivery and stored receipt at matched pressure

All six native batches completed at time 1. The four fresh batches each
returned one A-to-C contribution and opened one local decision on C. The
two silent batches completed the identical first operator words and never
called the local selector. In each matched pair the pre-response projection
agreed exactly, including C's stored receipt. Each member's AL and EN waits
went from zero to one during the batch and stayed there. The ordinary
dispatches totaled eighteen and the closing actions totaled four.

| First order | Pressure at C before the local decision | Fresh delivery | Spent receipt at matched pressure |
| --- | ---: | --- | --- |
| A,B,C | 0.08934309655 | NAV raised pressure to 0.59797753832; EPI and capacity stayed fixed | No action; pressure stayed at 0.08934309655 |
| C,B,A | 0.08629797124 | RA changed EPI from 0.32882922409 to 0.31628316341 and capacity from 1.03978873577 to 1.08116061504 | No action; EPI and capacity stayed at their batch values |

Changing B's preparation for the matched controls preserved both fresh
responses. Reading each returned report and inbox again had no effect.
The earlier [equal-opportunity comparison](#order-dependent-receiver-action)
also produced NAV in the A-first arm. Its pressure endpoint differed:
it reordered the graph for a second batch. The present reaction retained
the original order; the [NAV jitter stream](../src/tnfr/operators/jitter.py)
uses the node offset as well as seed and draw count.

Five independent admission controls passed. Two recipients ended the batch
without a closing choice; two senders to one recipient opened one choice
that proposed IL and abstained. A failed first batch retained an earlier
delivery without opening a decision. A rejected closing NAV and an
injected failure after its write both preserved the completed batch.

For this law the contribution from the current invocation distinguishes
the two matched endpoints' opportunities. A stored magnitude or endpoint
pressure alone cannot do so. This supplies one additional action within
the same structural instant. The law neither starts the first batch nor
dispatches another OZ from its local NAV or RA. Sustained activity and
the formation of the triangle require their own mechanisms. On an
[isolated unit edge](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#isolated-pair-selected-oz-delivery-bound)
the same default choice and transport combine to keep even a selected
OZ below the delivery floor under the stated conditions.

The [scientific evaluator](../tests/operators/test_batch_arrival_recipient_action.py)
and [admission controls](../tests/operators/test_batch_arrival_recipient_admission.py)
use the opt-in engine entry. Local directory
`artifacts/batch-arrival-recipient-action-20261130/` contains the scientific
record `result.xml` (SHA-256
`f1c749e8273d9479953db72bd117857c123b52ebb45516a68fede2625e36c9a3`),
`admission.xml` (SHA-256
`16cd148413d677e53e5dcda2921d429f8f08e9efff759ff7421c7e1cd268b7d8`)
and the pre-run source archive (SHA-256
`042850d7d1d8a2c630bcd22a44844921aef2ba65ea783b9b55b573062a0f2012`).
