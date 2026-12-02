# Operator origin and closure of a structural pulse

<a id="operator-pulse-closure"></a>
<a id="operator-pulse-causal-closure"></a>
## 1. A causal model must close the action and its occurrence

Symbols are local to each numbered section: `m`, `k`, `g`, `b`, `h` and `d`
name different quantities in different sections. The Reception mixing
coefficient, for example, is `k` in section 20 and `g` in section 37. Read a
formula with the definitions of its own section.

The question here is whether structural operators can constitute a dynamics
that produces and maintains a pulse. An operator need not be an additional
acting entity: it can name a transformation realized in an NFR's state and
relations. A constitutive law specifying that transformation and its
activation is a legitimate hypothesis. It does not have to be derived from
nothing. Its consequences must, however, follow from the law actually
specified, rather than from the operator's name or intended interpretation.

The [operator mechanism audit](../OPERATOR_MECHANISMS.md#operator-mechanism-and-activation-audit)
distinguishes the implemented action, its admission, its selection and its
realization. The [native occurrence owner](../NATIVE_OPERATOR_DYNAMICS.md#native-selector-memory-and-occurrence)
already proves that equal instantaneous physical coordinates can give
different realized operators when consumed selector memory differs. Its
[decision-clock comparison](../NATIVE_OPERATOR_DYNAMICS.md#native-selector-clock-admission)
also shows that changing outer runtime calls changes the event schedule,
even when the continuous elapsed time and internal substeps agree.
Those results are retained; they are not new evidence in this study.

The retired [continuous pulse results](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/GLOBAL_PULSE_HYPOTHESIS.md#global-pulse-hypothesis)
concern a complete conservative sine law with declared pressure and held
capacities. They remain valid under those premises. They do not by themselves
derive that law, or the occurrence of its pulses, from the general operator
runtime. The following audit changes the causal question without changing
those frozen proofs or installing a new runtime law.

A deterministic autonomous hybrid completion specifies:

- The state z, including every consumed structural coordinate, target and
  support association, retained history, grammar state and selector memory.
- Every continuous row `z_dot=F(z)`, its units and clock, and any boundary
  inputs. State-dependent pressure is specified independently of the
  subsequently measured form rate.
- The actual event maps, admission conditions, state-dependent guards and
  selection or tie-breaking rule, with an explicit ordering for coincident
  events. A supplied periodic list is a different occurrence hypothesis.
- How pressure, histories and policy state are updated after each event,
  and what happens if a requested event is inadmissible. A fallback cannot
  silently replace the action used in a theorem.
- A domain and existence rule between events, including exclusion or an
  explicit treatment of infinitely many events in finite elapsed time.

This specifies what the structure does and why the model requests an action
at a particular state. It needs no intentional agent or additional operator
substance. A configured guard remains a constitutive postulate unless a
further realization argument derives it from retained interactions.
A proposed continuous generator of an operator needs its own continuous
family and limit proof; a registered zero-duration jump is not already such
a generator. The present result instead uses existing primary jump maps.

## 2. Observation recurrence and predictive state return are different

A pulse observation must be stated first. Repeated excursions of signed
form, a recurring local phase, a return of a complete structural state and
a return of the state sufficient to predict future events are different
claims. In particular, equality of one observed EPI value does not imply
equal capacities, pressure, next-event time or future waveform.

No return theorem here requires absolute clock time or an unused cumulative
log counter to return. The clock origin can be shifted. A proposed quotient
of lifecycle or history records is legitimate only when it preserves the
future law and occurrence rule on the selected domain. The existing
[collective action and occurrence criterion](../OPERATOR_MECHANISMS.md#collective-operator-descent)
owns that sufficiency requirement. Discarding capacity while retaining a
flow that consumes it is not an autonomous closure merely because one form
observation repeats.

Fix a finite interval containing finitely many admitted events. For each
labeled constituent let x be its signed form and let `Delta x_e` be its
actual form jump. Under the unforced nodal row,

\[
x(T)-x(0)=\int_0^T\nu_f(t)p(t)\,dt+\sum_e\Delta x_e.
\]

Thus exact form return requires cancellation of the continuous contribution
and every event increment. If a declared Gamma term is present, its integral
must be added; it cannot be hidden in an operator label. Clipping changes
the actual increment and must be retained rather than replaced by a nominal
gain. This identity imposes no sign on the pressure integral.

For a strictly positive capacity along all continuous segments and event
endpoints, the independent necessary return balance is

\[
\boxed{\quad
\log\frac{\nu_f(T)}{\nu_f(0)}
 =\int_0^T\frac{\dot\nu_f}{\nu_f}\,dt
   +\sum_e\log\frac{\nu_f(e^+)}{\nu_f(e^-)}.
\quad}
\]

For a nonzero pressure of fixed sign the analogous balance uses
`log(|p(T)|/|p(0)|)`, its continuous logarithmic derivative and all pressure
reset ratios. A pressure zero or sign change requires the original pressure
row and jump identity instead; no logarithm is assigned there. Circular
phase return additionally requires its admitted lift increment to be an
integer multiple of `2*pi`. Support, constituent associations and consumed
memory must also return, or descend through an independently justified
identity equivalence.

For any declared differentiable storage S, the corresponding exact identity is

\[
S(z(T))-S(z(0))=
 \int_0^T DS(z)F(z)\,dt+\sum_e[S(z(e^+))-S(z(e^-))].
\]

It counts event work separately from continuous change. None of the names
Emission, Coherence or Silence supplies a universal storage sign. For
example, the conditional relational storage `E_D+beta*V` has no explicit
capacity term, so a capacity-only Silence event changes that storage by
zero even while it changes future mobility. This is not a claim of zero
work for every possible constitutive model or of universal physical energy.

## 3. A strict capacity loss excludes positive-capacity return

Consider a fixed set of existing targets. Between events capacities are
held. The selected events are Emission (AL), Coherence (IL) and Silence
(SHA), on their admitted branches, with no other capacity writer.
Emission preserves capacity even when its lifecycle code clears silence
metadata. Coherence also preserves capacity. Silence has the ideal map

\[
\nu_f^+=s_e\nu_f^-,\qquad 0\le s_e<1.
\]

These statements follow from the existing
[Emission and Silence proposals](../../src/tnfr/operators/al_sha_stage_proposals.py),
[primary glyph kernels](../../src/tnfr/operators/__init__.py) and
[factor contracts](../../src/tnfr/operators/factor_contracts.py).
Public Coherence may additionally change phase; that does not restore
capacity. The conclusion below therefore does not rely on removing its
phase proposal.

For any target starting with positive capacity, if every applied Silence
factor is positive, exact real composition gives

\[
\nu_f(T)=\nu_f(0)\prod_{e\in\mathrm{SHA(target)}}s_e.
\]

The empty product is one. A nonempty product is strictly below one, so no
interval containing such an event can return the target to its initial
positive capacity. A zero factor instead sets its capacity to zero, which
also cannot return to the positive initial value under these maps. The
result is independent of the form trajectory, event order, waiting times
and whether event selection is state-dependent. Choosing a different time
of occurrence cannot reverse a one-way change in another coordinate.

On a fixed finite population, total capacity is nonincreasing and decreases
strictly when any positive target undergoes a strict attenuation. Therefore
allowing a permutation of the retained constituent labels cannot restore
the whole capacity state either. Birth, removal, a capacity-transfer law,
an adaptation policy or an additional capacity-increasing event changes
these premises and must be accounted for separately.

This is a necessary-condition obstruction to exact structural return in
this selected model class. It does not exclude repeated EPI observations,
finite active episodes or pulses under other operator combinations and
continuous laws. Zero capacity freezes the unforced form row only; it does
not prove absence of the NFR or freeze every other coordinate.

### 3.1. Represented endpoints and pressure contraction

The source admits factors below one but promises nonincrease, not strict
decrease for every binary64 operand. Near the subnormal boundary a positive
attenuated product can round back to its source value. The shared Silence
kernel rejects a positive product rounded to zero, but a positive rounded
fixed point is a different case. Consequently the represented corollary
uses actual endpoints: if all accepted changes are nonincreasing and at
least one is strictly decreasing, positive capacity return is impossible.
Nominal `s<1` alone cannot certify that strict represented event. Exact
ideal products and represented endpoint claims remain distinct.

The same argument applies to stored pressure in the narrower model with
held pressure between events, no refresh or other pressure writer, and
Coherence factors `0<r_e<1`. Emission and Silence preserve stored pressure,
so a target with `p(0)!=0` satisfies

\[
p(T)=p(0)\prod_{e\in\mathrm{IL(target)}}r_e.
\]

A nonempty product excludes return to the original nonzero pressure.
A zero retention gives the separate zero-pressure case. Actual represented
strictness again needs its endpoint, not only its nominal factor.
A constitutive pressure refresh or a fresh relational pressure law can
change this product and lies outside the held-pressure premise. The general
native runtime includes such policies and is not identified with this
restricted event/flow composition.

More precisely, let a declared constitutive completion assign `p=P(y)`,
where y contains every consumed argument of that pressure law. A primary
Coherence event that holds y fixed changes the stored value to `r*P(y)`.
A subsequent refresh from the unchanged y restores `P(y)` exactly in the
ideal law. Unless `P(y)=0` or `r=1`, these are different pressure states.
Thus the held-pressure composition and the refreshed composition are
different complete models, even with the same primary glyph and without
any appeal to history or log counters. If an event also changes y, its
actual new arguments must instead be used in the refresh.

A finite source control uses the actual
[`default_compute_delta_nfr`](../../src/tnfr/dynamics/dnfr.py) kernel on a
unit-weight two-node edge, forms `(1/8,3/8)`, equal capacities one and equal
phases `1/4`. The explicit `DNFR_WEIGHTS` select `epi=1` and
`phase=vf=topo=0`. Each node's fresh pressure is its neighbor's form minus
its own, giving `(1/4,-1/4)`. Primary Coherence with retention `1/2` on the
first node changes only its stored pressure to `1/8`; refreshing restores
`1/4` because the constitutive arguments are unchanged. This control
excludes public/staged phase alignment. It establishes a concrete breaker
of the held-pressure premise, not a maintained pulse or a new occurrence
law.

### 3.2. An increasing operator need not undo Silence

Expansion (VAL), with its edge-aware form change disabled, multiplies
capacity by its configured factor and leaves pressure unchanged. Its
standard factor is `1+delta`, while standard Silence uses `1-delta`, with
`delta=1/(4*pi)`. In exact real arithmetic one of each gives

\[
\nu_f^{\rm final}=(1-\delta^2)\nu_f^{\rm initial}
                       <\nu_f^{\rm initial}.
\]

Thus their standard factors are not inverses. The source's separately
represented constants and endpoint products require the same finite
arithmetic distinction above. With edge awareness enabled Expansion also
changes form, whose actual event work and return balance must be retained.
Other admission and grammar conditions are not implied by this capacity
calculation. Balancing capacity alone would still leave any unreplenished
pressure contraction, form change and consumed memory to be closed.

## 4. An autonomous threshold completion with recurrent form excursions

A constructive countermodel shows why an occurrence rule alone is not the
missing maintenance mechanism. This is an explicitly supplied ideal hybrid
law built from the three primary maps, not an engine integration, a claim
about all public operator side effects or a newly derived universal law.
It is autonomous: its event guard uses current state, not an external
periodic schedule.

Take one retained target with state `(x,p,nu_f,theta)`, fixed support and
constant theta. Choose `b>0`, a form threshold L with both L and `H=L+b`
strictly inside the declared hard-clipping interval, and `0<r,s<1`.
Between events declare all rows explicitly:

\[
\dot x=\nu_f p,\qquad \dot p=\dot\nu_f=\dot\theta=0,
\qquad p<0,\quad\nu_f>0.
\]

At the downward crossing `x=L`, apply the ordered primary word
`Emission -> Coherence -> Silence` exactly once:

\[
(x,p,\nu_f,\theta)^-=(L,p,\nu_f,\theta)
 \longmapsto (L+b,rp,s\nu_f,\theta)^+.
\]

The positive jump removes the state from the guard. One may equivalently
use a reset latch rearmed only after leaving the guard; it supplies no
period. Each next event is the first downward crossing. The retained
pressure is a declared constitutive state, not a pressure reconstructed
from an observed form derivative. It is also not the fresh native pressure
formula or the conservative sine pressure. Disabling or changing that
holding law would define a different model.

The units are `[b]=[L]=[x]`, dimensionless r and s, and
`[p]=[x]/([nu_f][t])`. No equality between capacity and observed pulse
frequency is assumed. A positive clock rescaling transforms every continuous
row and the inferred event times together.

### 4.1. Exact event map and elapsed times

Prepare the post-event section at time `t0=0` with
`x0=H`, `p0<0` and `nu0>0`. Let n count completed subsequent events. At
the post-event section after event n,

\[
x_n=H,\qquad p_n=r^n p_0,\qquad\nu_n=s^n\nu_0.
\]

On its following flight,

\[
x(t)=H-\nu_0|p_0|(rs)^n(t-t_n),\qquad
\Delta t_n=t_{n+1}-t_n=
       \frac b{\nu_0|p_0|}(rs)^{-n}.
\]

The formula follows by solving the declared constant-rate row and setting
its endpoint to L. It is not a numerical trajectory. Since `0<rs<1`, the
flight lengths increase geometrically and their sum diverges. Thus this
ideal model has no accumulation of infinitely many events in finite time.
Its successive form excursions have the same endpoints and jump amplitude,
but they do not have a common elapsed period. Capacity and pressure both
drift, and the next duration is different at each repeated high-form state.

For `q=rs` and `B=b/(nu0*|p0|)`, the event times are exactly

\[
t_N=B\frac{q^{-N}-1}{q^{-1}-1}.
\]

Each completed excursion satisfies the form balance
`integral(nu_f*p dt)=-b` followed by the form jump `+b`.
Over N excursions the two totals cancel. In contrast, the capacity and
pressure log changes are `N*log(s)` and `N*log(r)`, both negative.
This gives repeated measured form excursions without positive-capacity or
nonzero-pressure structural return, even though the event times are
endogenous to the supplied guard. The observation x alone is insufficient
to predict the next duration.

### 4.2. A dyadic example and its admission boundary

Use exact parameters in declared structural units,

\[
L=\frac18,\quad b=\frac14,\quad H=\frac38,\quad
p_0=-1,\quad\nu_0=1,\quad r=s=\frac12.
\]

The nonclipped primary event maps give

\[
p_n=-2^{-n},\qquad\nu_n=2^{-n},\qquad
\Delta t_n=\frac{4^n}{4},\qquad
t_N=\frac{4^N-1}{12}.
\]

The first three threshold times are `1/4`, `5/4` and `21/4`.
These are exact consequences of the hypothetical completion, not a recorded
simulation or a claim of represented accuracy for arbitrary n. Ideal real
positivity for every finite n is not an infinite binary64 execution promise.

The optional strict public/staged Emission policy additionally requires
capacity at least `VF_BASAL_THRESHOLD`, whose default is `1/2`.
The comparison explicitly sets `EPI_LATENT_MAX=1/2`, whose form ceiling
also admits L in this example. At the first two threshold
requests the capacities are respectively one and one half; at the third
request capacity is one quarter and fails that default necessary gate.
Assuming the other live grammar and execution conditions are admitted,
this therefore permits only the first two complete words under that
capacity policy. This is a local admission statement, not a claim that
primary-map algebra supplies every lifecycle or grammar premise. Coherence
and Silence retain their own gates. No replacement action is silently
inserted at the third threshold.

More generally, for a positive Emission capacity floor `nu_min`, initial
capacity at least that floor and repeated constant attenuation s, the
number of such guard requests that can meet the capacity floor is at most

\[
1+\left\lfloor
      \frac{\log(\nu_0/\nu_{\min})}{-\log s}
       \right\rfloor.
\]

Equality of the pre-event capacity with the floor is allowed. This ideal
formula counts requests before the next attenuation; represented decisions
use admitted actual values. Removing the optional floor changes the policy
but does not remove the declining capacity and pressure or restore a period.
Clearing Silence's latency metadata in Emission is not replenishment.

## 5. What an operator-derived maintained pulse still requires

The selected operators can participate in a declared autonomous occurrence
model. The explicit guard completion shows this without invoking an
external acting entity or prescribing a period. Its repeated form events
nevertheless fail the stronger return requirement because two consumed
channels decay. A pulse claimed to be exactly periodic in predictive
structural state, or periodic after a justified identity equivalence, must
close those channels as well as its chosen observable. A maintained but
aperiodic signal or an asymptotic regime is a different claim and need not
return exactly after a finite interval.

For positive recurrent capacity, the general log balance requires enough
continuous replenishment, capacity-increasing events or admitted transfer
to compensate all negative jump contributions. For recurrent nonzero
pressure, its actual evolution and refresh must likewise balance its
contractions. Form return has its independent flow/jump requirement, and
phase, support and predictive memory retain theirs. These are necessary
conditions, not a sufficient existence or stability theorem.

In particular, the finite strict-loss argument excludes exact return; it
does not assert that every variable attenuation sequence tends to zero.
Strict factors approaching one can have a positive infinite product.
The explicit constant-factor threshold model has the stronger decay and
growing-wait properties proved above under its own premises.

The compensating mechanism may use existing operators, a justified native
adaptation/pressure law or a newly stated constitutive premise. It need not
be an external periodic forcing, but it must be declared and evaluated with
its actual target associations, ordering, admission and work balance.
A state-dependent restoration is still a specified law until its structural
realization is proved. Exactly canceling numerical gains does not select
when either action occurs, establish recurrence of every other channel,
or prove attraction of a pulse.

The result excludes only the selected nonreplenishing compositions, not
the entire operator catalog or the user's operator-origin hypothesis.
It identifies a concrete closure obligation that an operator-derived pulse
model can meet or fail. No scalar EPI excursion is thereby identified with
a material particle, a universal clock or a measured atomic property.
The research program owns which restorative mechanism is investigated next.

<a id="fresh-dissonance-receiver-opportunity"></a>
## 6. Can a committed arrival open a receiver decision?

The [preceding source-to-receiver comparison](../STRUCTURAL_OPERATORS.md#selected-dissonance-receiver-action)
gave C a native visit in both arms. Here the observable is whether C
executes an action at all when the two post-source pressure fields match.

**Rule and comparison fixed before evaluation.** At one external start,
measure population Sense Index and consult the default selector on A. Only
a request for Dissonance (OZ) dispatches the strict singleton stage. On
successful return, inspect that invocation's committed contributions for a
delivery from A to C. Exactly one such delivery opens one local decision
on C, with freshly measured Sense Index. Under this restricted rule only
a selected and grammar-admitted Transition (NAV) executes the direct
glyph. A different receiver proposal ends the decision. A source refusal
cannot open it. A receiver dispatch failure must preserve the earlier
committed source and restore the receiver to its post-source state.
Reading retained evidence is passive. The caller owns the graph during
the invocation. The rule advances neither structural time nor visit counts.

Use two copies of the preceding unit triangle at structural time 1 with
seed 43, strict grammar, default factors as in that study and no pressure
refresh or flow. A, B, C have capacities (1/2, 6, 1), forms (1/4, 11/32,
11/32), phases (0, 2 pi/3, 0), and zero waiting counts. A starts with
pressure 1/2 and word AL IL OZ IL. B starts at zero pressure, and B and C
have word AL IL. Use `g=(pi+1)/pi` as represented and `z=(g-1)/4`.
Start C at 1/32 with frequency-weighted delivery enabled, or at the
represented sum `1/32+z` with delivery disabled. Both start with empty
arrival histories. Predict OZ on A and one new source glyph in each arm.

At the return from the source stage compare every node's form, capacity,
phase and pressure. A should hold `g/2` and C should hold `1/32+z` in
both arms. Check on each post-stage state that the default selector would
choose NAV on C (normalized pressure about 0.16814 and Sense Index about
0.29702). An independent diagnostic reading must not dispatch an action.
The prediction is one newly committed arrival and one C word extension in
the delivered arm. With delivery disabled the receiver should retain AL IL
and the matched pressure. In neither arm should B act or A get a second turn.
Budget two source offers, two singleton OZ stages and at most one local
receiver dispatch in the matched pair. Stop on occurrence, absence or a
named mismatch. Separately check a stale stored receipt, passive rereading,
a non-OZ source proposal, a non-NAV receiver proposal and failures on
either side of the source commit. These controls test the execution contract.

**What the matched state can predict.** Let P contain every node's
form, capacity, phase and pressure at the return from OZ, with the
same graph, time and selector policy. If the two cuts have identical
P, a deterministic decision rule depending only on P must give the
same answer on both. A rule that opens one opportunity in the delivered
arm and zero in the other therefore requires additional information.
This is the necessity half of the
[marked occurrence corollary](../OPERATOR_MECHANISMS.md#marked-occurrence-corollary);
the later matched pairs of this chapter apply it to their own observations.
For this invocation one bit suffices: whether the just-committed stage
delivered to the named receiver. The receiver still needs the structural
state and grammar to select and execute its glyph.

**Observed pair.** Both source stages committed OZ and left the exact
same four primitive readings on all three nodes. At that cut A held
pressure 0.6591549430918954 and C held 0.11082747154594769. Applying
the default selector to a detached copy of each cut gave C normalized
pressure 0.16813569056478544, Sense Index 0.2970241191623109 and NAV.
The two real executions then gave the following receiver outcomes.

| How C acquired the matched pressure | Fresh A→C contributions | C's final word | C's final pressure |
| --- | ---: | --- | ---: |
| Prepared at that pressure, delivery disabled | 0 | AL IL | 0.11082747154594769 |
| Started at 1/32 and received the increment | 1 | AL IL NAV | 0.5888253579332168 |

The implementation consulted C only in the second arm. A ended at
AL IL OZ IL OZ, B retained AL IL, the clock remained at 1 and all waiting
counts remained zero. Rereading either result had no effect. A matching
older ledger entry also left C idle. Separate controls recorded a non-OZ
source proposal without a stage and a non-NAV receiver proposal (RA)
without a receiver glyph. Strict rejection of OZ produced no arrival.
A failure injected after NAV wrote its effects restored the post-OZ
receiver state, including its random stream, and retained the source commit.
The [executable comparison and controls](../../tests/operators/test_dissonance_arrival_opportunity.py)
exercise the [opt-in occurrence rule](../../docs/contracts/OPERATOR_EVENTS.md#dissonance-arrival-decision).

Two checks added after review further delimit the result. With the same
delivery but B named as the receiver, the stage recorded A→C and neither
peer acted. With C named and its permitted pressure magnitude capped at
0.1, C's post-delivery pressure exceeded the cap. The canonical Transition
validator rejected NAV, C retained AL IL and its received pressure, and
A retained its committed OZ. An arrival can therefore open a decision
even when the chosen operator cannot execute.

Within this rule, the first operator's delivery supplies the occasion
for a second node to act. Its pressure helps determine which action it
would select. The source's initial occasion and the rule connecting the
two are still supplied. The pair measures a single response at fixed
structural time. A mechanism for starting or repeating a pulse remains open.

<a id="emission-dissonance-floor-crossing"></a>
## 7. When does a held Emission first open a source decision?

**Comparison fixed before evaluation.** Use the preceding prepared
triangle at structural time 1, with seed 43, strict preconditions and
enabled grammar in raise mode. Use unit edges, phases (0, 2 pi/3, 0),
capacities (1/2, 6, 1) and pressures (1/2, 0, 1/32) in A, B, C order.
A starts with word AL IL OZ IL, B and C with AL IL, and all native
waiting counts are zero. The receiver is C in both arms. Use the
default Dissonance (OZ) gain, enable frequency-weighted delivery and
disable OZ noise as in section 6. B and C start at form 11/32. Only A's
initial form differs. Write m for the represented signed OZ floor,
the binary64 value of 0.2 in this preparation.

Start one [held Emission (AL) episode](../EMISSION_EPISODES.md#emission-episode-semigroup)
on A and C. Use serial Euler, no forcing or pressure refresh, and the
fixture's latent ceiling 1/2. During the hold the exact affine rows
have slopes (1/4, 0, 1/32). Under these premises A's form increases
strictly. Starting below m it reaches m for the first time after
`(m-x_A)/(1/4)`. End the episode at that hit or the common horizon
3/16, whichever comes first. Equality with the horizon counts as a hit.
Require the elapsed time, absolute stop and A's attained form to
agree with the exact calculation. Commit AL once on each moving node.

| Starting form on A | Predicted first-hit delay | Clock at stop | Forms at AL completion (A, B, C) | Predicted actions after AL |
| --- | ---: | ---: | --- | --- |
| m − 1/32 | 1/8 | 9/8 | (m, 11/32, 89/256) | A selects OZ, then C selects NAV |
| m − 1/16 | 1/4 (beyond the horizon) | 19/16 | (m − 1/64, 11/32, 179/512) | No source or receiver offer |

Only a verified crossing invokes the [fresh-arrival rule](#fresh-dissonance-receiver-opportunity)
at the attained clock. Predict one strict singleton OZ on A, one new
A→C contribution of `(g-1)/4` and a grammar-admitted Transition (NAV)
on C in the early arm. The predicted suffixes after the initial words
are AL OZ on A and AL NAV on C. In the late arm each appends AL alone.
B keeps AL IL in both. Check the actual flow, both words, receipt,
pressure and waiting counts. Budget two episodes and at most one source
offer across the pair. Stop on the observed chain or a named refusal.
The calculated time 1/4 for the late arm is outside the observation.

Entry and AL verification failures restore the entry state. Once AL
is verified, a rejected OZ must retain the committed episode and its
clock. A rejected NAV must retain both AL and the delivered OZ.
Additional contract checks cover these boundaries, exact-hit equality,
initial eligibility, unsupported numeric endpoints and unowned motion.
The initial AL, threshold policy and first-crossing rule are supplied.

**Observed result.** The [two reserved runs](../../tests/operators/test_emission_dissonance_floor.py)
returned the clocks and all three AL endpoint forms in the table. Each
run completed one activation on A and one on C. B kept AL IL, and all
native waiting counts stayed at zero. The AL evidence identified the
three held rates and a single interval with no pressure refresh.

* At 9/8, the source selector read A at m after its AL completion and
  chose OZ. The stage raised A's pressure to 0.6591549430918954 and
  delivered 0.07957747154594769 to C. The fresh receiver decision
  chose and executed NAV at 9/8. C's final pressure was
  0.5888253579332168. A ended at AL IL OZ IL AL OZ and C at AL IL AL NAV.
* At 19/16, A was still 1/64 below m. Both native selectors remained
  uncalled. A ended at AL IL OZ IL AL with pressure 1/2 and C at
  AL IL AL with pressure 1/32.

The first comparison used Git base `f24cb5ac` with local changes,
dispatcher blob `2ee35db62ed01b44b14101e72b660379802287c8` and test blob
`5c8b36a2c3fcd2a5821c8913b68e01676ddf360f`. Separate controls confirmed
that a horizon just below the hit cannot activate it by rounding; a
hit exactly at the horizon opens the decision. Strict source rejection
retained the completed AL. Strict receiver rejection also retained the
committed OZ and the pressure it delivered.

A subsequent chart-boundary check used a different OZ floor, 3/16.
At a delay of 1/8, C's exact affine endpoint was either 3/8 or
3/8 + 2^-57. Both rounded to the same binary64 value, the configured
hard upper bound 3/8. The maintained dispatcher admitted equality and
restored entry on the overshoot before consulting A. For the reserved
pair, both moving rows ended strictly inside the hard chart.

**Implication for a pulse.** Given the initial AL and the first-crossing
rule, the source's initial form and rate determine the time of its
decision. The native selector and grammar still determine whether OZ
executes, and the new delivery opens C's decision. These are distinct
conditions. The caller still identifies the source and receiver. At the
observed early endpoint A remains at m with positive pressure and capacity.
Further positive held AL would increase its form, so it could not reach m
again from below on that continuation. A second upward crossing needs a
mechanism that first restores A below m. Pulse recurrence remains open.

<a id="competing-emission-floor-crossing"></a>
## 8. Which emitting node gets the first decision?

**Comparison fixed before evaluation.** In section 7 the caller named
A as the source. Here A and C are both candidates. For each emitter i
with represented form x_i below the same floor m and positive held
rate r_i, its upward crossing delay is `d_i=(m-x_i)/r_i`. Strict
monotonicity gives exactly one root for each held row. The smaller
delay identifies the first node independently of the order of either
the candidates or the graph. With two unequal delays this node is
unique. A smaller initial gap can outweigh a smaller growth rate.

Use the same triangle, structural start 1, horizon 3/16, seed 43,
hard chart, serial Euler and strict grammar as in section 7.
Take m as the represented default signed Dissonance (OZ) floor 0.2.
Keep the input pair (A,C) and the graph order (A,B,C) in both arms.
The initial forms of A and B are m − 1/32 and 11/32. Only the initial
form of C differs. Capacities (1/2,6,1) and pressures (1/2,0,1/32)
give rates (1/4,0,1/32). The same held Emission (AL) owns both moving
rows. No forcing, pressure refresh or other population visit occurs.

With A's delay fixed at 1/8, C can gain exactly 1/256 of form by that
time. C therefore wins for an initial gap strictly below 1/256; above
it, A wins. Equality is the tie case. The two preparations lie on
opposite sides of this boundary.

| Initial gap on C | Delays on (A,C) | First node and clock | Forms (A,B,C) at AL completion | Predicted decisions after AL |
| --- | --- | --- | --- | --- |
| 1/128 | (1/8, 1/4) | A at 9/8 | (m, 11/32, m − 1/256) | A chooses OZ; its delivery opens C's NAV |
| 1/512 | (1/8, 1/16) | C at 17/16 | (m − 1/64, 11/32, m) | C proposes RA; the restricted dispatcher ends the offer |

When the first crossing lies within the horizon, commit AL to that
point and verify both attained forms, both rates and the clock. Only
then consult the winner. An OZ proposal can execute a strict stage
and deliver to the other candidate. In the first arm predict exactly
one A→C contribution and one admitted Transition (NAV). In the second
arm C's pressure normalized to A's is 1/16, below the cutoff 0.133.
Its Sense Index is in the middle band. Predict Resonance (RA) as C's
proposal, zero OZ or RA executions and zero selector calls on A.
Compare actual source, proposals, immutable delivery, words and final
pressures. Both moving nodes must record one AL and B must retain AL IL.
The later root extrapolates the held row beyond this experiment.

Under this rule equal delays have no unique source. Reject the pair
before any writes, including when those equal delays exceed the horizon.
For distinct delays beyond the horizon, close AL at the horizon with
no source offer. Include a hit exactly at the horizon. Entry or AL
verification failures restore entry. A later OZ refusal retains the
completed AL and a NAV refusal retains the completed AL and OZ.
The budget is two episodes and at most two source offers across the
reserved pair. Stop at the first offer or a named refusal in each arm.
Use distinct preparations for order, tie, rounding and failure controls.

**Observed result.** Both [reserved executions](../../tests/operators/test_competing_emission_dissonance_floor.py)
reached the predicted clock and all three forms in the table. When A
crossed first, it chose OZ at pressure 1/2. A single contribution of
0.07957747154594769 brought C's pressure to 0.11082747154594769.
C then chose and executed NAV at the same clock, 9/8. Final pressures
were (0.6591549430918954, 0, 0.5888253579332168). A appended AL OZ
and C appended AL NAV to their initial words.

When C reached m first, its selector proposed RA at 17/16, with C's
pressure still 1/32. The OZ-only dispatch policy ended the source offer
there. A and C each appended AL alone. No arrival was recorded, A
received no selector call, and all three pressures retained their
initial values. In both arms B kept AL IL, each moving node completed
one activation, and the native waiting counts stayed at zero.

On a separate preparation, reversing the supplied pair and the graph
iteration order independently preserved C as the winner. Equal delays
before, at and beyond the horizon all refused before AL. Another case
had distinct exact forms that would round to the same floor at the
winner's clock. That case also refused before any decision.

This establishes selection of the first source and its time on this
prepared pair under the common crossing rule. The experiment supplies
the two eligible emitters, their initial AL and the rule. It ends at
the first opportunity. Whether the RA proposed by C can move it back
below the threshold is a question about executing that operator under
its own admission and phase-compatible neighborhood.

The comparison was run on Python 3.13.6 with checkout base `f24cb5ac`
and local changes. The dispatcher, test and pre-evaluation chapter
have Git blobs `9795af00eff15b71b1d1d271d96e7204d42f0ff0`,
`d82d05616ed2e9337da904a6cc6e3ef3f8de7989` and
`c4ac154c82fdaeb5c90bd733a9459c6c7ac66df8`, respectively.

<a id="selected-resonance-floor-return"></a>
## 9. Can the selected Resonance return its emitter below the floor?

**Comparison fixed before evaluation.** Section 8 stopped when the winner
proposed Resonance (RA). Here an opt-in rule gives that same proposal
one strict singleton RA stage on the winning node. The operator reads
its own phase-compatible neighbors under U3. The caller supplies the
emitting pair (A,C), the first-crossing rule and the option to execute RA.
A retained proposal cannot authorize a later action.

Use two unit triangles with graph order (A,B,C), initial clock 1,
horizon 3/16, seed 43, strict preconditions and grammar in raise mode.
Use the hard chart, serial Euler and no forcing or pressure refresh.
Keep the words, waiting counts and operator factors of section 8.
With the represented signed floor m = 0.2, the initial forms are
(m − 3/64, 11/32, m − 1/512), capacities (1/2, 6, 1) and
pressures (1/2, 0, 1/32). A and C start one held Emission (AL).
Their delays are 3/16 and 1/16. In both arms C should win at 17/16
with forms (m − 1/32, 11/32, m). A and C should each have appended
AL once. Only C should receive a selector call.

Keep C's phase at zero. Swap phases 0 and 2 pi/3 between A and B.
C sees the same multiset of neighbor phases, the same capacity and the
same normalized pressure 1/16 in both arms. Predict the same RA choice.
The U3 gate should admit just the aligned neighbor. For that neighbor's
form y, the stage computes `(1-d)*m + d*y` in binary64, with the
configured mixing factor `d=1/(2*pi)`. The following predictions use
the two products and the addition in that order.

| Phases (A,B,C) | Predicted sole RA neighbor | y at 17/16 | Predicted C form after RA | Position relative to m |
| --- | --- | ---: | ---: | --- |
| (0, 2 pi/3, 0) | A | m − 1/32 | 0.19502640802837828 | Below |
| (2 pi/3, 0, 0) | B | 11/32 | 0.22287852306945996 | Above |

Both neighbor signals exceed the runtime amplification threshold. Predict
C's capacity `1+1/(8*pi)` = 1.0397887357729738, pressure 1/32, phase
zero and word AL IL AL RA in both arms. Compare the actual committed
stage, U3 neighbor, before/after forms and operator word. Enable the
existing RA metrics to read the admitted count and mean. A and B must
retain their post-AL primitives and words. The RA jump consumes no
additional structural time. Check for zero OZ deliveries and waiting
counts unchanged. Budget two AL episodes, two winner decisions and
at most two RA stages across the pair. Stop at RA completion or refusal.
Separate contract controls use other inputs to check that a rejected
RA retains the verified AL and that reading a result is passive.

**Observed result.** In the [two reserved executions](../../tests/operators/test_competing_emission_resonance.py),
C reached m at 17/16 with the predicted AL forms. Each run made one
selector call on C. Its measured sense index was 0.303182632871242 in
both runs and its choice was RA. The real U3 proposal identified A
alone in the first run and B alone in the second. The committed stage
reported one influenced neighbor and that neighbor's predicted form.
All digits of both predicted final forms in the table matched the
engine. C's final capacity was 1.0397887357729738, its pressure was
1/32 and its phase was zero. Its word ended AL IL AL RA at the same
clock. A and B retained their post-AL primitives and words. There was
no OZ delivery and the waiting counts stayed at zero.

On independent preparations, strict refusal preserved the completed AL
and repeated reads of an earlier result left the graph unchanged.
An injected failure after RA had written the form, capacity, word and
metrics restored the full post-AL graph, including its prior telemetry.
The existing restricted entry still ended at the RA proposal. A
horizon-only stop and a successful OZ/NAV path each left RA unexecuted.

Thus, on this prepared triangle the neighbor whose form enters RA
determines whether C leaves its first hit below or above m. Exchanging
the two neighbors' phases preserved C's measured selection, but changed
the relation between phase compatibility and neighboring form.
The lower branch meets the starting-form condition for a future upward
crossing. A further Emission and the rule that would initiate it remain open.

There is also a numerical limit on immediately reusing the exact-hit
dispatcher. Suppose the low branch continued under a second AL on A and C.
A would reach m after 1/8. C's ideal delay from its represented post-RA
state would be 179192535600708/1170698040742801 (about 0.153065).
At A's hit, C would still lie below m, with ideal form
57383232986279489/288230376151711744. This exceeds its nearest binary64
value by 2^-58. The dispatcher requires both endpoint forms to be exact.
These deductions from the held rows motivate observing a second episode
at a fixed clock. The two executions above ended at RA.

The pair ran on Python 3.13.6 with checkout base `f24cb5ac` and local
changes. The dispatcher, reserved tests and pre-evaluation chapter have
Git blobs `7b56bbec0605bee79dcbb0149f99d7f57f5d6b49`,
`cdd6171295b7702f76788c64a468c255ad765f7f` and
`0eded2a4945281ffa6d02694f465528d4f2ca765`, respectively.

<a id="post-resonance-second-emission-passage"></a>
## 10. Does a second Emission carry the same emitter across again?

**Comparison fixed before evaluation.** Section 9 identified a strict
Resonance (RA) that returns C below the floor. Supply a second held
Emission (AL) on (A,C) after that jump and end it at one fixed time.
A second passage means that the admitted, continuous C row goes from
strictly below to strictly above the same floor in that episode.
The first hit, instantaneous RA and subsequent AL have distinct records.

Use the section 9 triangle and policy with phases (0, 2 pi/3, 0),
seed 43, graph order (A,B,C), clock 1, first horizon 3/16 and the
represented floor m = 0.2. The two preparations have capacities
(1/2, 6, 1), pressures (1/2, 0, p), and forms (m − 11/256, 11/32,
m − p/16). Compare p = 1/32 then 1/16. Matching the first hit requires
changing C's starting gap together with its pressure. Keep the original
strict grammar, unforced serial Euler, hard chart and zero waiting counts.

A's first delay is 11/64. C should reach m after 1/16 in both arms,
when A is at m − 7/256. Require one actual C selection and an admitted
RA on C with just A in phase. At 17/16 predict the same live C form
x = 0.195648107024831 and capacity k = 1.0397887357729738 in both
arms, with C's pressure p preserved. Use these represented x and k
in the affine continuation. The pressure contrast now changes the
held slope r = k*p from the same post-RA form.

Offer the existing [episode executor](../../src/tnfr/operators/emission_episode.py)
one more AL of duration T = 3/32 on (A,C). Require fresh admission.
On its held row the delay to the floor is (m−x)/r. B is stationary.
A has another 7/64 before reaching m and should end at m − 1/256.
The signed errors below are the expected binary64 C endpoint minus
the ideal x + r*T computed as a rational from the represented inputs.
For this common x, k and T, the ideal row ends above m precisely when
p > (m−x)/(k*T), about 0.04464387. Both chosen pressures scale k
exactly in binary64. For another pressure the represented product and
endpoint rounding would each require verification.

| C pressure | Ideal delay from RA | Predicted C endpoint at 37/32 | Signed error | Second passage by 37/32 |
| --- | --- | ---: | ---: | --- |
| 1/32 | 156793468650620/1170698040742801 | 0.19869436308666588 | +13/2^60 | Absent |
| 1/16 | 78396734325310/1170698040742801 | 0.20174061914850075 | −3/2^59 | Present |

Both ideal endpoints have distance greater than 1/1024 from m. Require
the actual rounding error to be less than 2^-56. Verify the two episode
boundaries, the second episode's full held rates, the separate rates
measured from its endpoints, and C's continuous history starting with
the post-RA sample. The earlier sample at m cannot serve as the start
of that continuous interval. Check the committed words, both activations
on A and C, and absence of an interior selector visit or OZ delivery.
The affine law and verified endpoints date a passage between samples.
An operator dispatch at that internal time would require its own rule.

Budget one execution per preparation, at most two AL episodes, one
selector visit and one RA stage in each. End at 37/32 or the first
failed admission or verification. On a separate preparation, withhold
the second call and then omit A from its targets. A has a positive
rate, so that incomplete call should refuse and preserve the RA cut.

**Observed result.** Both [reserved runs](../../tests/operators/test_post_resonance_emission_passage.py)
reached the first floor at 17/16, selected RA once on C and admitted A
alone as its neighbor. Both second episodes began with the predicted
x and k. Their endpoint records matched the table, including the two
signed rounding errors. A finished at m − 1/256 and B stayed at 11/32.

At p = 1/16 the admitted C row rose from 0.195648107024831 to a
represented endpoint of 0.20174061914850075. Its positive constant
slope gives a unique interior floor passage about 0.066966 after RA.
At p = 1/32 the endpoint was 0.19869436308666588. Monotonicity then
places the whole second interval below m. The longer delay in that
arm extrapolates the row beyond the observed interval.

In each run C's continuous history held exactly two samples, its post-RA
EPI at 17/16 and its final EPI at 37/32. Its word was AL IL AL RA AL.
A and C recorded two activations each. The selector was called once
on the first hit, and there were no OZ deliveries. In the independent
control, reading the first episode and then offering AL only on C
left the full post-RA graph intact. The executor refused the unowned
positive row on A.

The pressure comparison establishes when the same reset can be followed
by a second crossing within a fixed interval under this held law. The
two samples and the held rate support the inferred crossing time. The
experiment supplied both the second episode and its duration. Whether
the node can use the outcome of RA to initiate further activity remains
a question about its decision inputs and occurrence law.

The single reserved pair ran on Python 3.13.6 at checkout base
`f24cb5ac` with local changes. The pre-evaluation chapter, test,
dispatcher and held episode source have Git blobs
`7d3a358af17c121d28c711c6b9126f8309e2dde2`,
`756e46bbe2983aac88ad8fbcc644330df76ec316`,
`7b56bbec0605bee79dcbb0149f99d7f57f5d6b49` and
`4826083d286e2a0f4d7297d81625b521d92a165c`, respectively.

<a id="post-resonance-selector-reset"></a>
## 11. Can the default selector recognize its emitter's return below the floor?

**Comparison fixed before evaluation.** Section 10 supplied the next
Emission (AL). To identify what could initiate another episode, first
ask what the existing selector can observe about the outcome of Resonance
(RA). Define a reset here as C reaching the floor m and then leaving
that same RA strictly below m. At this known first-hit boundary the sign
of C's post-RA EPI minus m distinguishes the two outcomes.

Retain the section 10 triangle, capacities (1/2, 6, 1), pressures
(1/2, 0, 1/16), clock 1, horizon 3/16, seed 43, strict grammar and
hard chart. Use the same unforced serial Euler path, stored words and
zero waiting counts. The initial forms are (m − 11/256, y, m − 1/256),
where m is the binary64 value 0.2. Fix phases (2 pi/3, 0, 0) and
compare y = 1/8 and 3/8 in that order. B is stationary during AL.
A and C have delays 11/64 and 1/16. Predict C's first hit at 17/16,
when A has form m − 7/256. Require one real choice of RA, C's strict
grammar admission and B alone in the actual U3 proposal.

With d = 1/(2*pi), compute C's RA output as `(1-d)*m + d*y` using
the runtime order of the represented operations. Predict C capacity
k = 1.0397887357729738, phase zero, pressure 1/16 and word AL IL AL RA
after the stage in both arms.

| Stationary B form y | Predicted C form after RA | Sign of C form minus m | Predicted fresh proposal on C |
| ---: | ---: | --- | --- |
| 1/8 | 0.18806337926810784 | Negative | RA |
| 3/8 | 0.2278521150410817 | Positive | RA |

After the committed stage, take one detached reading by the same measured
default policy. Recompute the population sense indices on the copy, prepare
the selector for C, and capture its actual normalized metrics and choice.
The capacity and absolute pressure maxima are 6 and 1/2, and C's phase
alignment to its two neighbors' circular mean is 2/3. Therefore its
predicted post-RA sense index is alpha*k/6 + beta*(2/3) + gamma*(7/8),
about 0.304569, between the thresholds 0.25 and 0.5. Its normalized
pressure 1/8 is below 0.133. The [prepared default selector](../../src/tnfr/dynamics/selectors.py)
also records normalized solver acceleration. Its choice on this branch
uses the sense index and normalized pressure. Waiting counters, a new
grammar admission and parametric filters do not enter this detached read.

Require agreement between arms on the selector inputs, thresholds,
proposal, clock and relevant word. Verify that the entire live graph,
including C's lineage, stays fixed across the extra reading. Use a
separate passive control that varies C's pressure across the selection
threshold to check that the read can distinguish a consumed input.
Budget one AL episode, one live first decision, one RA stage and one
post-RA proposal on a copy per arm. Stop there or at the first failed
check. Matching inputs with opposite reset labels would rule out any
deterministic classification from those same inputs alone on this pair.

**Observed result.** In the [paired engine test](../../tests/operators/test_post_resonance_selector_reset.py)
C reached m at 17/16, selected RA and admitted B alone in both arms.
Its committed forms matched the table. The signed margins from m were
approximately −0.01193662 and +0.02785212. At this clock
the word on C was AL IL AL RA, and A and C each had one AL activation.

Both fresh post-RA reads returned the same trace. The measured sense
index was 0.3045691816885259, the normalized pressure was 0.125 and the
normalized solver acceleration was 0.25. The thresholds, normalization
maxima, sense weights, capacities, pressures, phases and recorded grammar
state agreed between arms. The prepared default branch returned RA.
The live clock, word, lineage and complete graph signature were preserved
across the read in each arm. In the independent control, raising C's
pressure from 3/64 to 3/32 changed the measured proposal from RA to
Transition (NAV).

The two distinct outcomes thus have the same decision inputs. Every
deterministic rule restricted to those inputs must give them the same
label, even if its thresholds are retuned. At a verified first hit
followed by a fresh RA, the additional comparison `EPI_C < m`
distinguishes the outcomes. A low EPI in an arbitrary snapshot also
occurs without such a reset. Establishing that the event happened
requires its preceding state or a record of the committed transition.
Choosing when to initiate a later Emission requires an occurrence law.

The single reserved pair ran on Python 3.13.6 at checkout base
`f24cb5ac` with local changes. The pre-evaluation chapter, test and
selector have Git blobs `f59579c424ea154186e816eb29d28e4ef4c62f85`,
`4cb3ca2934794a1338e109a4fa38303400632f3c` and
`69cebe8b76f9ba5a78b85f507ed113905a63ef4c`, respectively.

<a id="resonance-waiting-emission"></a>
## 12. Can a completed Resonance open a visit that admits a further Emission?

**Comparison fixed before evaluation.** Supply one constitutive rule on
a closed pair: if its last member is the first to hit the common floor
and actually executes Resonance (RA), give the pair one native visit at
that clock. A previous RA record confers no visit. The new rule links
two events. The native waiting memory supplies the terminal request,
and the existing [waiting Emission](../EMISSION_EPISODES.md#native-waiting-emission)
owns the duration, admission and commit. A first member choosing RA,
another winning glyph or a horizon-only stop cannot open this visit.

Use a unit edge with graph order (A,C), both phases zero, capacities
(4,1), pressures (1/4,1/32), word AL IL on both nodes and clock 1.
Use the hard scalar chart, serial Euler, seed 43, strict preconditions
and grammar in raise mode, with forcing, noise and pressure refresh off.
Initialize stored sense indices (0,1), use the builtin default selector
and record RA metrics. Select the IL event-domain activity policy.
Use floor m = 15/32, strictly open upper latent bound H = 1/2 and first
AL horizon 3/16. Start C at m − 1/512 and vary only A's initial form
between 1/8 and 11/32 in that order. C's native AL waiting count starts
at its limit of two. The other waiting counts start at zero. A held AL
records activations and leaves native waiting counts to their own visit.

C should win after 1/16 at 17/16. The two possible A delays are 11/32
and 1/8. Predict that C's measured sense index lies in the middle band
(about 0.424), with normalized pressure 1/8, so C selects RA. U3 reads
only A, now at y = 3/16 or 13/32. With d = 1/(2*pi) compute C's RA
form x as `(1-d)*m + d*y` in runtime binary64 order. C keeps pressure
1/32 and reaches the same represented capacity k = 1 + 1/(8*pi) in
both cases. Both x lie below m.

Freshly measure the pair's sense indices before the native visit. A's
index should exceed 0.5 (about 0.942) and lead to Coherence (IL). Set
the IL pressure-retention factor to zero, leaving A stationary and C
with the only positive row, r = k/32. The visit should raise C's AL
count from two to three and request AL. Fix the configured AL gain to
b = k/16 before either run. This choice makes the live quotient b/r
exactly two on the binary64 clock. The caller supplies no duration for
this second episode. A request with a prospective endpoint at or above
H must refuse before any terminal AL movement.

| Initial A form | Predicted C after RA | Predicted C after adding b (binary64) | Expected terminal outcome |
| ---: | ---: | ---: | --- |
| 1/8 | 0.4239876722554044 | 0.48897446824121527 | Complete at 49/16, above m and below H |
| 11/32 | 0.45880281605675655 | 0.5237896120425674 | Refuse at 17/16, leave C at its post-RA form |

The waiting executor compares the exact sum of the represented x and b
with H. That sum equals the displayed computed endpoint in the first
arm and exceeds the second computed endpoint by 2^-54. On the positive
held row, a full gain finishing above m and strictly below H requires
`m-b < x < H-b`; represented completion must also pass. Here the lower
bound is about 0.40376320 and the upper bound about 0.43501320.

Verify the actual first-hit result or cut, the committed RA and its
peer, the live peer IL, the waiting request, both clocks, C's words and
activation counts, and whether its waiting count resets. In the
refused arm the visit increments and the earlier operators remain
committed. On distinct inputs check the absent, old and wrong-member
RA cases and the terminal member that is not yet due. Budget one
first AL, one first decision, one RA, one linked visit and at most
one terminal AL per arm. Stop at its completion or first refusal.

**Observed result.** In both [reserved executions](../../tests/operators/test_resonance_waiting_emission.py),
C reached m at 17/16 and selected RA. Its only neighbor A supplied the
predicted form. Each RA opened exactly one native visit. A's refreshed
sense index was about 0.941700 and A executed IL, taking its pressure
to zero. In both arms C's waiting count rose to three and its request
for AL passed grammar. Its capacity, pressure, candidate rate, gain
and candidate duration agreed across the two arms.

* In the deeper reset C reached 0.4239876722554044 after RA. Its
  terminal AL completed at 49/16 with EPI 0.48897446824121527. C's
  two continuous samples span that interval from the post-RA form. Its
  word was AL IL AL RA AL, its activation count was two and its AL
  wait reset to zero. A retained its form 3/16 and its one activation.
* In the shallower reset C reached 0.45880281605675655 after RA.
  A full gain would have taken it to about 0.5237896120. The executor
  refused before the hold. The clock remained at 17/16, C kept its
  post-RA form, word AL IL AL RA and one activation, and its AL wait
  stayed at three. A retained its peer IL and its form 13/32.

The difference is the room for a whole AL below H. The reset depths
were about 0.04476233 and 0.00994718. For this gain a depth greater
than about 0.03373680 was needed for the endpoint to stay below H.
Both arms left RA below m and both had a due request. Only the deeper
reset gave a completed upward passage during the admitted AL. The
shallower arm establishes refusal of this particular full gain.

Independent controls verified that an earlier RA or a current RA on
the first member opens no visit. A fresh last-member RA with insufficient
wait kept the peer IL and produced no terminal AL. A failed publication
of the measured sense indices restored the full post-RA state. The
[opt-in API](../../docs/contracts/OPERATOR_EVENTS.md#resonance-waiting-emission)
supplies the rule linking RA to a visit. This study also supplied the
first AL, unequal initial waiting counts, gain and IL retention. It
establishes one conditional transition. Formation of the initial waiting
difference and any sustained rhythm remain open.

The reserved pair ran once on Python 3.13.6 at checkout base `f24cb5ac`
with local changes. The pre-evaluation chapter, tests and linked
executor have Git blobs `60dfab396681f2c346a8259906f1d4002685c145`,
`78cd7713b65199415052659f8e366cd2828783b7` and
`2df09850757c4dd4d3b1563e5207ec5227d77476`, respectively.

<a id="equal-emission-waits"></a>
## 13. Can the pair acquire unequal Emission waits through complete visits?

The preceding Resonance (RA) comparison needed C to be due for Emission
(AL) while A could still choose Coherence (IL). Can two initially equal
AL waits reach that decision through the [native visit](../../src/tnfr/dynamics/selectors.py)?
An observation here is the pair of AL counts **between completed visits**.
Each visit includes both members of the same fixed pair in graph order.
Use independent, graph-owned AL and Reception (EN) counters, the unchanged
builtin default selector, enabled grammar in raise mode and a common fixed
nonnegative integer AL limit `L`. The batch owns the counter writes.
The nodes may have different forms, operator words, pressures, sense
indices and EN waits. Supplied visits may occur at different clock times.

**Conditional invariant.** Starting with both AL waits zero, after any
uninterrupted prefix of `k` completed visits each AL wait equals
`k mod (L + 1)`. To prove it, suppose the common entry count is `q`
with `0 <= q <= L`. The batch increments both counts before choosing
either request. There are two cases.

1. If `q < L`, each incremented count is at most `L`. A due EN can
   take priority over the free selector on one member. The free builtin's
   possible proposals are IL, Dissonance (OZ), Mutation (ZHIR),
   Transition (NAV) and RA. A blocked ZHIR either skips or substitutes
   IL under the configured abstention policy. The [strict grammar](../../src/tnfr/operators/grammar_dynamics.py)
   accepts the resulting candidate or raises. None of these completed
   branches clears an AL wait. Both members leave with `q + 1`,
   even if their returned words differ.
2. If `q = L`, both incremented counts exceed `L`. The batch requests
   AL on each member ahead of EN, independently of their local metrics.
   On a completed visit both dispatches returned and each cleared its own
   AL wait. The common exit count is zero. The [opt-in held realization](../../src/tnfr/operators/waiting_emission.py)
   also clears the last member's AL wait only on a successful commit.

The base case and these two transitions give the formula, including
`L = 0`. It holds for as many visits as actually complete. Selection
precedes ordered dispatch, so an observer between the first and second
AL resets can see unequal counts. A rejection on the second member can
preserve that split. Such a prefix cannot supply a completed visit in
the induction. A separately invoked held AL writes its operator word
and activation lineage while preserving native waiting memory, as
established by the [handoff comparison](../EMISSION_EPISODES.md#waiting-emission-handoff).

**Source and control design fixed before execution.** Use the real
[native batch](../../src/tnfr/dynamics/selectors.py) on the existing
[ordered unit pair](../../tests/operators/test_waiting_emission_batch_ownership.py)
with the inherited seed 43, scalar binary64 state, structural clock 1,
strict grammar and serial selector. Its nodes A then C start with the
word AL IL, separate wait maps, stored sense indices 0 and 1, zero
phase, unit capacities and pressures 0 and 1/4. Use ordinary direct
glyphs and supply the visits at clock 1 without advancing the flow.
The measured fields are the incremented counts and request reasons,
actual glyph returns or abstentions, retained words and exit waits.

* In the first preparation set `L = 1`, the EN limit to 3, AL waits to
  (0,0) and EN waits to (2,3). On the first visit A should abstain from
  ZHIR under the skip policy and C should return EN. Predict AL waits
  (1,1). On the next visit the increment to two should request AL on both,
  even though A is also overdue for EN. Predict two AL returns, AL waits
  (0,0), and words AL IL AL on A and AL IL EN AL on C. The EN asymmetry
  is a supplied challenge to the invariant.
* On a fresh pair set `L = 0` and both kinds of waits to zero. Give C
  the supported legacy word AL IL OZ OZ OZ with excess U2 debt. Both
  should request AL immediately. Predict an AL return on A, strict U2
  rejection on C, surviving AL waits (0,1), and no appended glyph on C.
  Stop at the rejection. It marks the limit of the completed-visit claim.

Budget one run of these two [controls](../../tests/operators/test_equal_emission_waits.py)
on Python 3.13.6, two complete visits plus one attempted visit. Stop on a
failed prediction and retain the discrepancy. The induction supplies the
general result. These checks test its correspondence to the live dispatcher.

**Observed control outcomes.** Both predictions held in one run on Python
3.13.6 at checkout base `f24cb5ac` with local changes. On the first
visit A's Mutation request abstained and C completed Reception. The
two words diverged while the AL waits advanced together to (1,1).
On the second visit both requested and completed AL in graph order.
The final waits were (0,0) and the words were AL IL AL and AL IL EN AL.
In the interruption control A completed AL and reset its wait. Grammar
rejected C's AL at U2, leaving (0,1) and C's original word. All three
calls retained clock 1. The pre-execution chapter, control and native
selector have Git blobs `c54cbd5a64126e7034b07023ea034f6f7b08bc79`,
`dddc95bf4f08fcf8a07c696f20dd1698cb20a98b` and
`69cebe8b76f9ba5a78b85f507ed113905a63ef4c`, respectively.

Thus the waiting difference used in the [Resonance comparison](#resonance-waiting-emission)
cannot be acquired from equal AL waits by this history of complete joint
visits, even with unequal local actions. In this law the AL counter counts
joint opportunities since the member's last native AL. To obtain a
one-member request from equal waits while keeping the common limit,
selector and successful-AL reset, a local opportunity law would have to
justify which member earns an increment. Changing only the interval
between joint visits leaves the invariant intact.

<a id="resonance-local-opportunity"></a>
## 14. Can one member acquire an Emission wait through its own Resonance?

**Proposed law.** On the closed unit pair, let the two positive held
Emission (AL) rows compete to reach the same signed floor. A unique
first hit supplies a member from its form, rate and initial gap. If the
measured default selector chooses Resonance (RA) and the strict
one-member neighbor stage commits, add one to that member's AL wait.
Leave the peer's AL wait and both Reception (EN) waits as found. Admit
this local increment only when its result is within the common AL
limit. The separate native pair visit still increments both waits,
chooses requests under the existing grammar and clears each AL wait
on its own successful native AL. The [invariant for pair visits](#equal-emission-waits)
still applies to histories using that rule alone.

The local increment is a proposed connection between the completed
stage and waiting memory. A passive result has no operation for
applying it again. This entry opens no joint visit. A subsequent native
dispatch of RA within a joint visit is accounted for by that visit's
own increment. Only the separate [first-crossing entry](../../docs/contracts/OPERATOR_EVENTS.md#resonance-local-opportunity)
can attach this local increment to the RA it executes. A tie has no
unique member and fails before the held AL. A cutoff before the hit or
a hit with a different selected action supplies no local increment.

**Comparison fixed before execution.** Use the hard scalar chart with
two phase-aligned NFRs, unit edge, separate AL and EN waits starting at
zero, words AL IL, and entry clock 1. Use serial binary64 Euler, seed
43, strict preconditions and grammar in raise mode. Supply the initial
two-member AL. The shared floor is `m = 3/8`, the latent ceiling is
`1/2` and the first AL horizon is `5/32`. The two roles start with
the following data.

| Role | Initial EPI | Capacity | Pressure | Held rate | Delay to the floor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Peer A | 1/16 | 4 | 1/4 | 1 | 5/16 |
| First to reach the floor, C | 3/8 − 1/256 | 1 | 1/32 | 1/32 | 1/8 |

At the unique crossing at clock `9/8`, predict A at `3/16` and C
at `m`. The fresh Sense Index on C should select RA, which reads its
aligned peer. With mixing fraction `d = 1/(2*pi)`, its resulting form
should be `(1-d)*m + d*(3/16)` in binary64 operation order. A's word
should be AL IL AL and C's should be AL IL AL RA. Only the proposed
law should give AL waits (0,1) in role order (A,C).

Supply two distinct ordinary native visits at the resulting clock.
The opportunity to call each visit comes from this protocol. Both
members have stored Sense Index 1 for ordinary selection. The separate
first-hit measurement is detached. Use event-domain Coherence (IL),
pressure retention 1/2, AL boost 1/32, AL limit 2 and EN limit 3.
Neither joint visit advances continuous time. Predict the following
from the actual decision traces, words and post-visit AL waits.

| Visit | Fresh RA with owner credit | Matched fresh RA with ordinary crossing only |
| --- | --- | --- |
| First joint visit | A and C return IL. Waits (1,2). | A and C return IL. Waits (1,1). |
| Second joint visit | A chooses IL freely. C is due and returns AL. Waits (2,0). | A and C choose IL freely. Waits (2,2). |

Check a change of node labels with roles preserved and a separate
reversal of graph insertion order with the same prepared roles. The
winner, returned glyphs and counts observed by role should agree for
these inputs. This comparison places no symmetry requirement on every
possible ordered native dispatch. Read the returned record twice before
the native visits and check that the waits and words stay fixed.

Reserve four complete histories (local increment, relabeled local
increment, reversed-order local increment, ordinary reference). Each uses
one held AL, at most one strict RA, then at most two native visits.
Use fresh preparations for three further controls. Tying the delays by
setting A's initial form to 1/4 should refuse before AL. A horizon of
1/16 should complete only AL. Giving C capacity 4 and pressure 1/128
keeps its rate and winning time but should select IL at the crossing,
which supplies no RA credit. Stop each control at the crossing call.
Evaluate the [histories](../../tests/operators/test_resonance_local_opportunity.py)
once on Python 3.13.6 after the source freeze and stop on a mismatch.
No repeated search over initial conditions is part of the comparison.

The separate [admission checks](../../tests/operators/test_resonance_local_opportunity_admission.py)
cover storage and event boundaries. Aliased or absent counter dictionaries
and a boolean AL count should reject before the first AL. With present
empty maps, only the credited member's AL key should be created. Starting
C at its AL limit should retain the completed RA and refuse the extra
increment. A strict RA pressure ceiling of 1/64 should preserve the
held AL and reject RA before any credit. Each such control ends at its
first return or expected refusal.

**Observed result.** All four histories reached the same crossing at
clock 9/8. The winner executed RA using the peer's EPI of 0.1875.
Its own EPI fell from 0.375 to 0.3451584481702696. With the new rule,
the actual returns on the first joint visit were IL and IL, with AL
waits (1,2). At the second joint visit, A freely selected IL while
C's wait reached three, bypassed its selector and requested AL. Strict
grammar admitted both. C's direct AL returned, reset its wait to zero
and raised its EPI to 0.3764084481702696. The final words were AL IL
AL IL IL on A and AL IL AL RA IL AL on C. Relabeling the members and
reversing insertion order separately gave the same observations by role.

With ordinary accounting, the same committed RA produced the same
post-RA form. Each member returned IL on both visits, the waits ended
at (2,2), and C retained EPI 0.3451584481702696. Thus the observed
terminal difference of 1/32 is the configured direct AL gain. It moved
C back above the floor in a point dispatch at 9/8. Dating the second
visit from this jump would use an effect to explain its own cause.

The tie stopped before AL, the early cutoff completed AL alone, and
the changed-capacity winner selected IL at the first hit. None earned
a credit. The six admission controls also matched their declared
outcomes, including preservation of a completed RA on credit refusal
and preservation of the preceding AL on RA refusal.

This is a reachable history from equal waits under a proposed local
counting rule. The initially unequal forms, capacities and pressures
selected which member reached the floor first. The initial held AL,
stored ordinary sense indices and both joint visits were supplied.
An autonomous decision time or a sustained rhythm remains open.
The seven scientific cases and six admission controls ran once on
Python 3.13.6 at checkout base `f24cb5ac` with local changes.
The pre-execution chapter, scientific cases, admission controls and
executor have Git blobs `bbaa2e978f25bd8573e1833186a4d53718fe402f`,
`8a9f0d77b97549eace89906ce919b5d640b26829`,
`852ac209aa99fa5756ddfcca87c705a4f48b8180` and
`bf85683f88b989e6ee27e35d7bb5035d355e86bd`, respectively.

<a id="positive-time-floor-visit"></a>
## 15. Can a later floor crossing determine the time of the second visit?

**Continuation law.** Start at the actual first joint Coherence (IL)
visit of the [local Resonance history](#resonance-local-opportunity).
Direct IL contracts pressure at the current clock. Its [implementation](../../src/tnfr/operators/__init__.py)
supplies neither the next positive interval nor a clock for a new visit.
For this conditional comparison the caller starts one further
[held Emission (AL)](../EMISSION_EPISODES.md) on both positive rows.
Both nodes keep their post-IL capacities and pressures throughout this
episode with phase and support fixed and no forcing or pressure refresh.
Its completion appends AL to both words and increments both activation
counts. It preserves the waiting counters. Starting this episode is an
additional premise.

The proposed occurrence rule offers one ordinary native visit when the
first member reaches the same floor during this new episode. For
initial form `x_i`, positive held rate `r_i` and floor `m`, compare
both exact delays `(m-x_i)/r_i` under the represented held law. A unique
minimum at or before the horizon fixes the elapsed time. An earlier
horizon ends the AL alone. Use a single serial Euler interval and a hard
form chart. At a hit the winner must reach the floor exactly. Any row
whose ideal endpoint lies below the floor must have its verified binary64
endpoint strictly below it as well. Monotone increase keeps those rows
below the floor on the preceding segment. The event time is the root
of the affine law, with an endpoint check on the actual solver step.
An earlier cutoff that rounds a form onto the floor is ambiguous.
The [older exact-endpoint comparison](#competing-emission-floor-crossing)
retains its stronger condition on both rows.

**Predictions fixed before execution.** Rebuild the section 14 history
from zero waits on fresh graphs using the actual first held AL, C's
committed RA, one local increment and the first native IL on each member.
Preserve every resulting coordinate. At clock 9/8 the AL waits should be
(1,2), the Reception waits (1,1), and both stored Sense Indices one.
Keep the common AL limit two, EN limit three, strict grammar in raise
mode, seed 43, binary64 serial Euler and no intermediate operator.

| Member | EPI at this cut | Capacity | Post-IL pressure | Held rate | Delay to m = 3/8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 3/16 | 4 | 1/8 | 1/2 | 3/8 |
| C | 0.3451584481702696 | 1.0397887357729738 | 1/64 | 1170698040742801 / 2^56 | 2150310427208500 / 1170698040742801 |

C's delay of about 1.837 extrapolates its row beyond the first stop.
The exact winner is A, even though C owns the earlier RA credit. Use
the two matched horizons below. Compare retained solver endpoints
with exact affine arithmetic on the represented inputs. The listed
error is the represented C endpoint minus its ideal value **before**
the prospective native visit.

| Horizon from 9/8 | Elapsed | Stop clock | A at stop | C at stop | C endpoint error | Predicted joint visit |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1/4 | 1/4 | 11/8 | 5/16 | 0.34922012291938276 | −1 / 2^58 | None |
| 1/2 | 3/8 | 3/2 | 3/8 | 0.3512509602939394 | +13 / 2^59 | Exactly one |

At the early stop predict AL waits (1,2). At the hit predict native
selection from the live waits after the held AL. A is free and should
choose IL. C's wait reaches three and its direct AL should pass grammar,
reset that wait and add 1/32 to its represented form. The final AL waits
should be (2,0). This terminal jump crosses the floor on C at the clock
already fixed by A. Neither this jump nor the earlier RA supplies a
second visit in the same call.

Reserve one execution of the [three histories and five boundary controls](../../tests/operators/test_emission_floor_visit.py)
on Python 3.13.6. The third history uses a horizon exactly equal to
3/8 and reverses graph order. Predict the same visit and outcomes by
role. Each history gets one new held episode and at most one native
visit after reaching the post-IL cut. Stop on a mismatch.

The independent controls place an ideal losing row less than one ulp
below the floor so that it rounds onto it, once at an early cutoff and
once at the other member's hit. Both must reject before AL. An exact tie
must reject even if the horizon comes first. The earlier exact-pair
API must still reject a rounded, clearly separated losing endpoint.
Finally, let the first native member return IL and let the second
request RA with an antiphase peer. The second member's U3 refusal
should retain the completed held AL on both members, the visit
increments and the first member's completed IL.

**Observed result.** The three histories acquired the same post-IL
forms, rates, phases and waits by role at clock 9/8. With horizon 1/4
the new held AL ended at 11/8. Its decision tuple was empty, its waits
remained (1,2), and C's EPI was 0.34922012291938276. With horizon 1/2,
A reached 3/8 after 3/8 units of structural time. The episode ended
at 3/2, before the supplied bound of 13/8. Its recorded endpoint on C
was 0.3512509602939394, still below 3/8. Both endpoint errors matched
the table. The held AL on both members was their second counted
activation and produced no native visit in its interior.

At the hit the engine opened one visit and observed A freely choose IL.
C's incremented AL wait of three forced an AL request, which passed
grammar and returned. That point dispatch increased C's EPI by 1/32
to 0.3825009602939394, above the floor, at the same clock. The final
AL waits were (2,0), with both EN waits at two. Reversing graph order
and placing the horizon exactly at the hit gave the same decisions,
words, forms and waits by role. Both round-to-floor controls, the tie
and the earlier exact-pair entry refused as predicted. In the final
control U3 rejected the antiphase RA after A completed IL. The new
held AL, its endpoint time and A's action all remained committed.

Under this law **A's trajectory times the visit, while C's earlier
Resonance changes which action is due**. The later jump on C is a
response within the visit. No recurrence follows from it. The initial
preparation, the RA-to-wait rule, first joint visit, start of the new
held AL and crossing-to-visit rule remain supplied. A larger horizon
allows the pair to determine the exact stop; it does not initiate the
episode. The evidence supports this single conditional transition.

The eight cases ran once on Python 3.13.6 at checkout base `f24cb5ac`
with local changes. The pre-execution chapter, tests, visit entry,
floor comparison and selector have Git blobs
`77adb49066125a1d36fcb5df7151d63dd595a64f`,
`d668ec7efd63e45a759a82e20b3a8f3659e7a34b`,
`512eec52ec99766cbcac5ff3e141be5408c80d8a`,
`e7dfcdb5d5f9259dda8804b30529fa5638f06a3b` and
`517ffba4eb630f487969a0cb362554671bf575d4`, respectively.

<a id="joint-emission-onset"></a>
## 16. What can initiate the two-member Emission at the post-Coherence cut?

At clock 9/8 the [acquired pair](#positive-time-floor-visit) has just
returned Coherence (IL) on A and C. Its first held Emission (AL) has
already completed, with one activation recorded on each node. The live
rates are 1/2 on A and `1170698040742801 / 2^56` on C. The [held
episode](../EMISSION_EPISODES.md#emission-episode-status) requires all
nonzero form rows to be targeted and checks positive rates on its
targets. Consequently the **only possible target set** for this episode
on the closed pair is {A,C}. This determines membership conditional
on a start. The clock, the activation counts and the two last IL words
contain no pending second episode.

**What changed at IL?** Each member halved its pressure while keeping
form, capacity, phase and support. Both rates were already positive and
both forms already latent. For a common retention `f = 1/2`, each ideal
delay to the floor changes from `d_i` to `d_i/f`. A's delay goes from
3/16 to 3/8. The ordering and the other member's ideal form at A's
hit remain the same because `(f*r_C)*(d_A/f) = r_C*d_A`.
These comparisons concern the held law if started on either side of
IL. Positive rates, the winning member and the geometry of this affine
path therefore give no new onset signal at IL. A fresh return also
differs from inspecting both last glyphs later. At the return and at
an immediate passive read the whole stored successor can be identical.
A rule of that state alone gives the same answer in both contexts.
Using a completion as a one-time cause requires an execution boundary
or memory of its consumption, plus a law explaining which transition starts AL.

**Occurrence routes on this preparation.**

| Existing route | What selects the start and targets | Consequence at the post-IL cut |
| --- | --- | --- |
| [Episode and first-floor APIs](../../src/tnfr/operators/dissonance_selection.py) and [native Emission windows](../../src/tnfr/operators/native_emission_window.py) | A call supplies the initial episode and names its participants or supplies the closed pair. A horizon may bound its duration. | Section 15 demonstrated admissible motion and a later timed visit after such a call. That visit comes too late to initiate the motion. |
| [Ordinary native batch](../../src/tnfr/dynamics/selectors.py) | At a supplied visit the selector makes per-member requests and dispatches point glyphs in order. | The next request is IL on A and AL on C. A point AL does not open a held episode. |
| [Waiting-driven held AL](../../src/tnfr/operators/waiting_emission.py) | A supplied pair visit may replace the last member's due AL with one held AL targeted only at that member. | The other positive row cannot be omitted. In order (A,C), the actual duration check is earlier than the target check. |
| [Resonance opportunities](#resonance-local-opportunity) | A fresh, selected first-crossing RA may credit its owner or open a visit under its respective rule. | The earlier RA has already credited C. Neither IL is a new RA. Reading that receipt adds no opportunity. |
| [Reception return](../EMISSION_EPISODES.md#reception-return-timing) | In its own active call, a committed Reception (EN) that lowered a receiver supplies its old and new EPI. Its recovery rule can start another two-member AL with a positive representable return time. | The fresh returns here were IL and IL. Each preserved EPI, so even a formal substitution into the EN recovery formula gives a zero form deficit. |

A scheduled flow can move both forms under its declared law. The
[episode lifecycle](../../src/tnfr/operators/emission_episode.py) includes
grammar admission, ownership of the moving rows and one AL completion.
Advancing a generic integrator or retaining a completed AL timestamp
cannot establish that this particular collective operator began.

**Waiting invariant.** Let `L` be the fixed common AL lag limit and
`q_i` a member's AL wait between completed ordinary joint visits.
The [two cases of the native transition](#equal-emission-waits) apply
to each member independently. A sublimit wait increments, since the
unchanged free selector has no AL branch and EN or abstention preserves
the increment. A wait at the limit forces AL ahead of EN and resets to
zero on a completed visit. Thus each visit advances each `q_i` by one
modulo `L+1`. Their difference modulo `L+1` is conserved, including
when their forms or words differ. From (1,2) with `L=2`, **no sequence
of completed ordinary visits can make AL due on both members together**.
This statement concerns the waiting policy. It does not require
simultaneous requests of other possible collective onset laws.
Interrupted visits, additional local credits and a different selector
have different transition rules.

**Controls fixed before execution.** Use four fresh copies of the
section 15 preparation, acquired separately from zero waits through the
initial two-target AL, the first hit and local RA credit on C, and a
single real IL/IL visit. Retain seed 43, clock 9/8, binary64 serial
execution, the strict grammar, default selector with stored Sense
Indices one, AL limit two, EN limit three, gain 1/32 and IL retention
1/2. The entry words are AL IL AL IL and AL IL AL RA IL. Each arm
stops at its stated boundary. No new two-target hold is supplied.

1. In order (A,C), observe both IL returns and inspect the identical
   stored successor without another dispatch. Then offer one real
   native waiting visit. A should return IL and retain pressure 1/16.
   C's wait reaches three. Its gain divided by its live rate gives
   `2^51 / 1170698040742801`. The reduced denominator is odd and
   greater than one, so exact binary64 duration admission should fail
   first. Expect waits (2,3), intact C word, clock and activation counts.
2. At the unchanged cut explicitly offer a C-only AL with representable
   duration 1/4. Predict refusal on A's unowned nonzero row and
   preservation of the full entry state. This isolates ownership from
   the duration failure in the first arm.
3. Reverse graph order to (C,A) while retaining roles. On the waiting
   offer C should complete a direct AL, gain 1/32 and reset its own
   wait. A is last and has no due AL. Its refusal should retain the
   point jump and waits (2,0) in role order, at the same structural time
   and with one held activation per member.
4. From a fresh (A,C) cut supply three ordinary joint visits. Predict
   returns (IL,AL), (AL,IL) and (EN,EN), with AL waits (2,0), (0,1)
   and (1,2). EN is due on the third visit. Check the returned words,
   EN counters and unchanged number of held activations. A return of
   the AL waits to their initial values is a cycle of these two
   counters; the operator histories advance.

Run these [four controls](../../tests/operators/test_joint_emission_onset.py)
once on Python 3.13.6 and stop on a mismatch. The all-prefix waiting
obstruction follows from the recurrence independently of this finite check.

**Observed result.** All four controls matched the predictions. The two
fresh IL returns and a passive read of that same successor left the clock
at 9/8 and the two held activation counts at one. With order (A,C), the
waiting offer retained A's second IL and refused C's inexact duration,
leaving AL waits (2,3). The separate C-only quarter-unit offer refused
the unowned A row and preserved the entry graph. Reversing the order
allowed C's point AL to return before the last-member check refused A.
The waits were then (2,0). Neither refused visit is a completed step in
the modular proof.

With ordinary accounting the three complete visits gave the following
observations, all at clock 9/8.

| Completed visit | A returned | C returned | AL waits (A,C) | EN waits (A,C) |
| --- | --- | --- | --- | --- |
| First | IL | AL | (2,0) | (2,2) |
| Second | AL | IL | (0,1) | (3,3) |
| Third | EN | EN | (1,2) | (0,0) |

Each member advanced three operator steps while retaining one held
activation. Ordinary visits can therefore produce individual emissions
and even a pair of receptions here. They conserve the initial offset
in AL waits. No currently applicable route examined above supplies the
onset of the two-member hold at the original post-IL cut. What is
missing is a fresh event and an occurrence law connecting it once to
the required target set; supplying the set or a duration addresses a
different question. The later EN returns belong to a separate history
with three supplied visits and cannot retrospectively justify section 15.
Their individual pre- and post-dispatch forms were not measured in this
comparison.

The four cases ran once on Python 3.13.6 at checkout base `f24cb5ac`
with local changes. The pre-execution chapter, control, native selector
and waiting executor have Git blobs `fa9a5a2f2337746c6b5438f84d27312f1dedc966`,
`d184381dbfe681d65006ef2c53bd519eedb3389c`,
`517ffba4eb630f487969a0cb362554671bf575d4` and
`512eec52ec99766cbcac5ff3e141be5408c80d8a`, respectively.

<a id="native-reception-full-return"></a>
## 17. Can the ordinary pair of Receptions initiate a full recovery?

**Prediction fixed before evaluation.** Keep the closed unit edge, aligned
phases, binary64 scalar forms, seed 43, strict grammar and waiting policy
of [section 16](#joint-emission-onset). Start two independent histories
with the same role assignments and opposite graph orders. Acquire the
post-Coherence cut in each, then supply three joint visits at clock 9/8.
The first two should return (IL,AL) and (AL,IL) by role (A,C). At the third
both should request Reception (EN) from their EN waits. For one additional
control, repeat the (A,C) preparation, copy its graph just before this
third visit and change only
the positive EN mixing factor to `2^-60`. The two binary64 blends should
then preserve both forms. Read each completed trace again and check that
the words, waits, clock and activation counts remain fixed. Evaluate one
third visit per graph. Stop on a discrepancy. Supply no further operator
or elapsed time.

Let the pre-visit signed forms be `a = 7/32` on A and
`b = 6780771787674931 / 2^54` on C. With one neighbor per receiver the
ordinary EN blend is `(1-m)*self + m*peer`, evaluated in that order with
binary64 operations and default `m = 0.24145300700522387`. Both dispatches
share the clock. The second must read the first member's committed form.
Check the staged receiver's local EPI and pressure bounds on the prepared
nodes. Compare the target, neighbor, input forms and mix passed to the
real kernel against the two dispatch endpoints. Predict the following role-labelled
values for the default mix.

| Dispatch order | A after its own EN | C after its own EN | Exact C loss |
| --- | ---: | ---: | ---: |
| A then C | 0.2568171063904888 | 0.34753275908575204 | 260089085202199 / 2^53 |
| C then A | 0.24762568908451751 | 0.3383413417797807 | 685756024621115 / 2^54 |

The native batch runs grammar and records the two point actions. The
[staged return](../../src/tnfr/operators/reception_return.py) obtains
its reference and successor from one committed EN within its own
compatibility-selected call. Compare the native lowering with that
timing criterion as a necessary test of the proposed transfer. A
raising or form-preserving EN has no positive loss to recover. Re-reading
the same transition cannot supply another occurrence.

For a C loss `D = b - C_after > 0`, the only candidate duration at
unchanged held rates is `T = D/r_C`. Use the represented rates
`r_A = 1/4` and `r_C = 1170698040742801 / 2^57`. Check exact binary64
representation of T and of 9/8 + T independently. Also check the ideal
endpoints of **both** moving members. Strict Emission (AL) requires
forms below the latent ceiling H = 1/2 throughout this positive linear
motion, inside the chart [-1,1]. In particular,
`r_A*D < r_C*(H - A_after)` is necessary. At the candidate endpoint C
would return to b. Predict that A reaches H first in both orders, even
on an exact clock. The predicted durations have common denominator
1170698040742801 and respective numerators 4161425363235184 and
5486048196968920 in the order of the table. These projections do not
advance the engine.

**Observed result.** All three [prospective cases](../../tests/operators/test_native_pair_reception_recovery.py)
passed once on Python 3.13.6. In both ordinary histories the kernel received
exactly the inputs predicted above. With A first, C read 0.2568171063904888
from its neighbor. With C first, it read 0.21875. In each order the live C
fell from 0.3764084481702696 to the corresponding table entry, and A rose.
Each EN was due to its waiting count and accepted by the grammar. The
represented clock stayed at 9/8, with one prior held activation per member.
The matched control returned the same two ENs and preserved both represented
forms. Its positive mixing contribution rounded away. Inspecting the
completed records caused no new dispatch.

On this unit edge the [ordinary dispatcher](../../src/tnfr/operators/__init__.py)
used the sole live neighbor. Its read carried no compatibility decision.
The staged crossing also uses the Reception kernel but selects its source
from a fresh compatibility decision after Resonance and delivers its own
EN observation to the return rule. The strict local EN checks passed
separately for both native receivers (EPI < 0.9 and signed pressure < 0.15).
The ordinary batch did not invoke that staged path. Transferring occurrence
from one path to the other would require an explicit new law.

| Order | Required time for C | Time for A to reach H | Time for A to reach chart edge +1 | Ideal A at C's return |
| --- | ---: | ---: | ---: | ---: |
| A then C | 3.554653 | 0.972732 | 2.972732 | 1.145480 |
| C then A | 4.686134 | 1.009497 | 3.009497 | 1.419159 |

All times in the table are elapsed from 9/8. The measured losses give
the two exact durations predicted above. Neither duration nor either
absolute return clock is representable in binary64. Independently, A
would leave the latent domain before C could recover, even with exact
time. The projections beyond that boundary describe the failed admission
test. No second held AL was executed. The real loss therefore supplies
a local reference without establishing an admissible joint recovery.

**Which part extends beyond these two observations?** With the same
rates, suppose C's represented forms before and after EN both lie in
[1/8,1/2) and A starts the proposed hold at a nonnegative latent form.
Every binary64 value in this band is a multiple of `2^-55`, so a positive
loss is `k/2^55` for a positive integer k. Set `p = 1170698040742801`.
The exact return duration is `4k/p`. Since p is odd, this duration is
dyadic only if p divides k, making it at least 4. A reaches H within
2 at rate 1/4. Hence no positive loss in that band can yield a return
meeting **both** tests at these rates. The obstruction depends on the
represented form band, the rates and the two-member target set.

The two ENs also yield a distinct joint observation. In exact affine
arithmetic each point EN multiplies the signed gap C minus A by
`1-m`. After the two dispatches at the same visit the factor is
`(1-m)^2` in either order, although the absolute forms differ. At the
observed binary64 endpoints the gaps are 0.09071565269526322 and
0.09071565269526319. Equal forms would make each member's ideal EN
increment zero on this edge. This provides an operator-defined reference
for comparing the two members without designating either old form as a
collective target. Reaching or acting on that reference remains open.

At checkout base `f24cb5ac` with local changes, the pre-execution
chapter and control have Git blobs
`9a14bc2e266f5c224bb5637135b875b4631ea44b` and
`cd6c058b77185e5307bcf444c8fca90235a8cff6`. The ordinary selector,
Reception kernel and staged return have blobs
`517ffba4eb630f487969a0cb362554671bf575d4`,
`c01f9a407d5c5e39d16ee399d8d5b7a320e0b185` and
`c36ab67d926891a2551bbd349b9e400ae1575fb7`, respectively.

<a id="held-pair-reception-contrast"></a>
## 18. Can the direction of local Reception reverse during a joint Emission?

**Prediction fixed before evaluation.** Use the two role-labelled graph
orders from [the ordinary EN/EN visit](#native-reception-full-return).
Reconstruct its native history once per order at clock 9/8, with seed
43, strict grammar, zero phase difference and an unchanged unit edge.
From each completed visit take three matched branches. Keep one idle at
9/8. On each other branch supply one joint [Emission episode](../../src/tnfr/operators/emission_episode.py)
on A and C, for elapsed time 1/4 or 1/2. Use the held binary64 Euler
law with one worker, no pressure refresh and no scheduled point events.
These are independent endpoints from the same state within each order.
The budget is four held episodes and two idle controls. Supply no
subsequent visit. Stop on the first discrepancy.

On this edge each node has just one source. A passive Reception (EN)
read on A gives `g = EPI_C - EPI_A` as neighbor mean minus target form.
The corresponding read on C gives `-g`. For positive mix and no clipping,
the ideal EN increment has the sign of the local read. Read both nodes
without applying EN. Verify the neighbor identities and graph state
before attributing a reversal to the held motion.

Let `a,c` be the two post-EN forms and `r_A,r_C` the held rates from
section 17. The real line from the represented inputs has
`g(s) = c-a - (r_A-r_C)*s`, with
`r_A-r_C = 34858098978221167 / 2^57`. For positive initial gap and
`r_A > r_C > 0` it has one positive zero, `s* = (c-a)/(r_A-r_C)`.
The common form there is `a+r_A*s*`. The crossing lies in the latent
domain if this form is strictly below H = 1/2, provided both begin
latent and the held law applies throughout.

| Prior EN order | Exact elapsed zero (common denominator 34858098978221167) | Common form at the ideal zero | First latent exit (elapsed) |
| --- | ---: | ---: | ---: |
| A then C | 13073503349601880 / 34858098978221167 | 0.3505794151 | A at 0.9727315744 |
| C then A | 13073503349601876 / 34858098978221167 | 0.3413879978 | A at 1.0094972437 |

Both zeros fall just after 3/8 (about 0.375049235 elapsed). Neither
zero nor its absolute clock is exactly binary64. This leaves open the
possibility that two rounded forms coincide on a represented clock.
For the two sampled durations predict each endpoint from the represented
initial form plus its rate times the duration, rounding as in Euler.
Check each form separately. The predicted signed observations on A are:

| EN order | Idle | After 1/4 | After 1/2 |
| --- | ---: | ---: | ---: |
| A then C | +0.09071565269526322 | +0.03024649006981983 | -0.03022267255562361 |
| C then A | +0.09071565269526319 | +0.030246490069819776 | -0.030222672555623664 |

Both moving forms must stay inside the latent domain and hard chart.
Verify the elapsed and absolute times, held pressures and capacities,
and one additional AL completion per moving member. The idle control
must retain the post-EN forms, words and single earlier held activation.
The two durations guarantee a separation much larger than a rounding
error if the rates and the assumed motion are realized.

**Observed result.** Both [paired comparisons](../../tests/operators/test_native_pair_reception_contrast.py)
passed on their first execution. The two idle controls stayed at clock
9/8 with C above A. All four moving branches completed exactly one
admitted AL on both members. At clock 11/8 the neighbor reading on A
was positive in both histories. At 13/8 it was negative in both.
The observed differences matched the forecast table. The two passive
source reads gave opposite signs and left each graph unchanged.

| Prior EN order | EPI of (A, C) at elapsed 1/4 | EPI of (A, C) at elapsed 1/2 |
| --- | --- | --- |
| A then C | (0.3193171064, 0.3495635965) | (0.3818171064, 0.3515944338) |
| C then A | (0.3101256891, 0.3403721792) | (0.3726256891, 0.3424030165) |

The endpoints in this table are displayed to ten decimal places. Each
branch took one Euler step with its declared rates. Relative to the
exact affine forms at those durations, C rounded upward by `15/2^59`
at 1/4 and downward by `1/2^58` at 1/2. A was exact after the A-first
preparation and rounded upward by `1/2^55` after the C-first one.
The observed sign margins exceed 0.03. The capture therefore
distinguishes the signs despite these rounding effects. No observation
was made at the ideal zero.

**What belongs to the pair?** Both forms increased under AL. A grew
faster, overtook C and became the neighbor with the higher EPI. Write
`V = g^2/2` for half the squared difference of the two forms. On the
ideal held segment its derivative is `g*(r_C-r_A)`. This product is
unchanged if the names of the two members are exchanged. It is negative
at the early sample and positive at the late sample, marking approach
and then separation. Each member's signed neighbor reading additionally
identifies the direction of its own ideal EN increment. These are
observations of the forms during one supplied motion.

**What started the motion?** The two ordinary ENs at 9/8 left both
rows with positive potential AL rates and no pending held AL. The [return rule](../../src/tnfr/operators/reception_return.py)
consumes a different, staged EN and the full-return timing already
fails on these states. The [waiting-driven entry](../../src/tnfr/operators/waiting_emission.py)
offers a terminal single-member hold on a supplied visit, which cannot
own both moving rows here. In all four branches the caller selected the
joint AL and its duration. Its event schedule was empty. Each word
advanced by one AL, both waiting counters retained their post-EN
values, and there was no subsequent EN or visit.

The configured Dissonance (OZ) floor of 3/8 enters a separate
implemented event rule. In the A-first preparation A was already above
that floor at the late endpoint, while both nodes remained below it in
the C-first preparation. A floor crossing is compatible with the pure
held episode used here. Opening a visit there requires the
[floor-triggered entry](#positive-time-floor-visit). This distinction
allows a comparison of the two existing execution paths with exactly
the same preparations and horizon.

The comparison used Python 3.13.6 at checkout base `f24cb5ac` with
local changes. The pre-execution chapter and test have Git blobs
`9e5dd97db26eacd257671ad99b79a26b4b664564` and
`61f077e85931fb63e9272e089081882f87c4d9d7`. The held episode,
Reception reader and event runtime have blobs
`4826083d286e2a0f4d7297d81625b521d92a165c`,
`c01f9a407d5c5e39d16ee399d8d5b7a320e0b185` and
`67cc0817f022b8a6d24c1bd50959a13e204a3c92`, respectively.

<a id="floor-visit-restores-pair-order"></a>
## 19. Can a floor-triggered visit restore the earlier ordering of the forms?

**Prediction fixed before evaluation.** Reconstruct the two actual
[post-Reception histories](#native-reception-full-return) on the same
closed unit edge. Use strict grammar, seed 43 and clock 9/8. Give the
existing [floor-triggered visit](../../src/tnfr/operators/waiting_emission.py)
one joint Emission (AL) of horizon 1/2 per history. It compares the two
held rows, stops at the first upward arrival at the configured Dissonance
(OZ) floor `m = 3/8` or the horizon, and offers an ordinary native visit
only on a hit. Use serial binary64 Euler, fixed capacities and pressures,
and the same graph orders as in [the pure AL comparisons](#held-pair-reception-contrast).
Those earlier controls provide the endpoints at the full horizon. Do not
rerun them. The budget is one new execution per order and at most one
terminal visit per execution. Stop on the first discrepancy.

For initial forms `a,c` and rates `r_A=1/4` and
`r_C=1170698040742801 / 2^57`, the ideal delays to the floor are
`d_A=(m-a)/r_A` and `d_C=(m-c)/r_C`. Both nodes start below m with
C above A. In both preparations A overtakes C near elapsed 0.37505
and is the first candidate to reach m. Graph order affects the earlier
EN inputs and hence the absolute forms from which the two rows start.

| Prior EN order | Candidate delays, A and C | Elapsed stop | Absolute stop | Expected source |
| --- | --- | --- | --- | --- |
| A then C | 0.4727315744, 3.3813 | 1064496871242723 / 2^51 | 3597771661638627 / 2^51 | A at m |
| C then A | 0.5094972437, 4.5128 | 1/2 | 13/8 | None within horizon |

Predict the represented held endpoints using the binary64 product and
sum for each row. In the A-first history A should equal 3/8 exactly,
with C at 0.3513729228837591. Thus `g = EPI_C - EPI_A` should be
−0.023627077116240902 immediately before the visit. The incoming AL
waits (1,2) should advance to (2,3) against a limit of two. Both EN
waits should advance from zero to one, below their limit. Predict
that A's free selector chooses Coherence (IL), preserving A's form
and halving its pressure. C's AL wait should force a point Emission,
adding exactly 1/32 to its form at the same clock. The expected new
gap is +0.007622922883759098. Check grammar, request origin and both
nodes' forms immediately around each native dispatch.

In the C-first history predict A at 0.37262568908451754 and C at
0.3424030165288939 at 13/8, exactly the previous pure-AL endpoint.
The gap should stay negative at this stop. Predict no point action or
wait increment. In both histories the positive continuous motion should
give each member one new held activation, leaving its count at two.
The terminal point AL in the A-first history should add no held
activation. The caller supplies the start and the floor rule. The sign
change in section 18 did not request the visit.

**Observed result.** The two [prospective executions](../../tests/operators/test_floor_visit_reception_contrast.py)
passed once on Python 3.13.6. Each row below starts at clock 9/8. The
held endpoint precedes any point action at the stop.

| Earlier EN order | Elapsed stop | Held endpoint (A, C) | Native returns (A, C) | Final gap C minus A |
| --- | ---: | --- | --- | ---: |
| A then C | 0.4727315744380447 | (0.375, 0.3513729228837591) | IL, AL | +0.007622922883759098 |
| C then A | 0.5 | (0.37262568908451754, 0.3424030165288939) | No visit | −0.030222672555623664 |

In the first row A reached 3/8 at clock 1.5977315744380447. The
decision observer read both forms just before and just after each
primitive returned. A's free selector chose Coherence. A's pressure
fell from 1/16 to 1/32 and both forms stayed fixed. C's incremented AL
wait was three against a limit of two. Its point Emission then raised
C to 0.3826229228837591 at that same clock. Its jump of 1/32 exceeded
its deficit of 0.023627077116240902. The two accepted actions left the
AL waits at (2,0) and EN waits at (1,1). Neither member executed OZ or
EN at the floor.

In the second row A would first reach 3/8 after 0.5094972436619299
units under the ideal held law. The call ended earlier, at clock 13/8,
with empty decisions and unchanged waits. Both represented forms agreed
exactly with the previously measured pure-AL endpoint. The first row
ended at the event, so it provides no observation at 13/8. In each row
the two nodes recorded their second held activation.

**Condition for recovering the ordering.** Let `h = m-a` be A's
initial distance from the floor and `g = c-a` the initial gap. If A
is first, its ideal travel time is `h/r_A`. C's deficit at that time is
`D = (1-r_C/r_A)*h - g`. For a visit that preserves A's form and adds
a positive boost b to C, the ideal ordering reverses at the jump exactly
when `0 < D < b`. Equality at the upper bound gives a tie. For an
engine event use the measured deficit and actual jump, after enforcing
the horizon, exact clock, grammar and chart. This separates three pieces
of predictive information on the pair. The absolute position relative
to the floor contributes to timing, the relative forms determine the
deficit, and the live selector and waits determine the point actions.

The visit restored which form was larger. It left A exactly at the
floor and C strictly above it. The [same event rule](../../src/tnfr/operators/dissonance_selection.py)
requires both to begin strictly below 3/8 with positive rates. It
therefore cannot start again from this successor. Whether the pair's
available operators can restore that entry condition is a different
question from whether C can take the lead once.

At checkout base `f24cb5ac` with local changes the pre-execution chapter
and test had Git blobs `fd216848ae813d5eac1d4f7017a80ed5cb6fbb69` and
`7a98e142c879c997fcfced6d57158a30e7156cb7`. The floor-visit entry,
floor calculation and native selector had blobs
`512eec52ec99766cbcac5ff3e141be5408c80d8a`,
`e7dfcdb5d5f9259dda8804b30529fa5638f06a3b` and
`517ffba4eb630f487969a0cb362554671bf575d4`, respectively.

<a id="closed-pair-floor-invariant"></a>
## 20. Can the restored pair return below the floor on ordinary visits?

**Result.** Every finite sequence of admitted ordinary visits from the
[restored A-first pair](#floor-visit-restores-pair-order) keeps both EPI
values at or above `m = 3/8`. This rules out a second upward floor visit
through this route, even if a caller offers arbitrarily many point visits.
The proof uses the actual rounded Reception update on the closed edge.

**Starting state and law.** At the stop clock `3597771661638627 / 2^51`,
A has form 3/8, capacity 4 and pressure 1/32. C has form
`3446360905845415 / 2^53`, capacity `1 + 1/(8*pi)` as represented in
the preparation, and pressure 1/128. Phases are aligned, the only edge
has weight one and both stored Sense Indices are one. Each node has two
held activations. The suffixes of the two words are EN AL IL and EN AL AL.
Each has prior Coherence and zero destabilizer debt. The native AL waits
are (2,0) and the EN waits are (1,1), in role order (A,C). Keep the
prepared selector, strict grammar in raise mode, hard chart [-1,1], and
ordinary point visits without a pressure or Sense Index refresh.

**Which actions can occur?** At an [ordinary visit](../../src/tnfr/dynamics/selectors.py)
each wait increments. A count above two forces Emission (AL), taking
priority over a Reception (EN) count above three. Otherwise, on a free
request, the default selector reads the stored Sense Index. Its first
branch chooses Coherence (IL) at or above 0.5. None of these three
direct actions writes the Sense Index. The choice therefore remains
within this alphabet at every visit. A returned AL resets its AL wait
and caps its EN wait at three. A returned EN resets its EN wait.

| Supplied visit after the stop | Requests (A, C) | AL waits after return | EN waits after return |
| --- | --- | --- | --- |
| 1 | AL, IL | (0,1) | (2,2) |
| 2 | IL, IL | (1,2) | (3,3) |
| 3 | EN, AL | (2,0) | (0,3) |

These are deductions from the counters and selector. All three requests
are reachable. With nonzero forms, nonempty histories and zero initial
debt, AL and EN add no debt and IL cannot increase it. The U3 coupling
and U4 context checks do not target these three operators. Thus the
[incremental grammar](../../src/tnfr/operators/grammar_dynamics.py)
admits these requests in this preparation. In raise mode, a refusal
would stop before the refused action, leaving any already returned
prefix. The strict latent ceiling on a held AL belongs to the episode
entry. The direct point dispatcher uses its own admission and projection.

<a id="rounded-reception-corner"></a>
**Lower-bound proof.** Write `x` for a receiver's represented form and
`y` for its sole neighbor's current form. Assume both are in [m,1].

- A point AL adds 1/32 before hard projection. The [Emission proposal](../../src/tnfr/operators/al_sha_stage_proposals.py)
  enforces a nondecreasing accepted form, including at chart saturation.
- A point IL halves stored pressure and leaves both forms unchanged.
  Repeated binary64 attenuation can eventually reach zero. This cannot
  lower EPI and can remove eligibility for a future positive-rate hold.
- The [Reception read](../../src/tnfr/operators/_reception_kernel.py)
  supplies exactly y as the one-neighbor mean. Before projection the
  [scalar kernel](../../src/tnfr/operators/_neighbor_epi_kernel.py)
  computes two rounded products and then a rounded sum,
  `F(x,y) = fl(fl((1-k)*x) + fl(k*y))`, with the runtime value of
  `1-k`. The two coefficients are nonnegative. Rounded multiplication
  by either coefficient and rounded addition are monotone on this
  finite chart, so the smallest output occurs at (m,m).

The represented mixing coefficient is `k = 271851918094053 / 2^50`
and its represented complement is `854047988748571 / 2^50`. At m
the two products, in kernel order, are exactly
`2562143966245713 / 2^53` and `815555754282159 / 2^53`. Their sum is
exactly 3/8. No intermediate rounding changes this corner value. Hard
projection is also monotone and fixes m. Hence every admitted EN on
this edge leaves the receiver at least m, even when it lowers that
receiver towards its neighbor. The second dispatch reads the updated
neighbor and satisfies the same bound.

The measured pair starts in [m,1]². The three maps above preserve that
region one dispatch at a time and also preserve the selector premises.
Induction gives the result for every finite prefix. An independently
supplied [admissible held AL](../../src/tnfr/operators/emission_episode.py)
also moves its targeted forms upward. A passive read or an idle clock
offers no visit. The [floor entry](../../src/tnfr/operators/dissonance_selection.py)
requires **both** forms strictly below m with positive rates. Its input
condition cannot be recovered under the specified actions.

This is an analytical closure of the question using the section 19
successor and the implemented maps. No additional trajectory was needed.
The [full runtime step](../../src/tnfr/dynamics/runtime.py) can refresh
pressure and Sense Index before selection and integrate afterward.
Such changes require their own analysis before transferring this result.

<a id="native-pressure-and-floor-return"></a>
## 21. Does reading the edge again restore access to the floor?

**Prospective comparison.** Reconstruct the measured A-first successor from
[section 19](#floor-visit-restores-pair-order) once, with seed 43 and
dispatch order (A,C), including both operator
words, waits and held-activation counts. At that clock make two detached
copies. Leave the stored pressures in one. In the other call the ordinary
[pressure refresh](../../src/tnfr/dynamics/runtime.py) once with one worker.
Check the effective callback and weights, the pressures before and after,
the unchanged forms, capacities, phases, edge and stored Sense Indices.
The callback may update its own caches.

Starting at `3597771661638627 / 2^51`, give each copy one externally
specified interval of length 1/8. Use the [event executor](../../src/tnfr/operators/event_runtime.py)
with an empty schedule, built-in binary64 Euler, one step, no physical
partitions and flow certificates enabled. Keep the prepared hard chart
[-1,1], absent Gamma, unexpanded dynamics and fixed capacities.
Budget one prefix and two segments, with no parameter search, new visit,
or selector call after the cut. Stop at the first mismatch and retain
the returned prefix. An unavailable preparation or certificate leaves
the affected claim open.

**Prediction.** On the unit undirected edge, write `h = pi/(pi+1)` and
`b = 1/(pi+1)`. The [native mixture](../../src/tnfr/dynamics/dnfr.py)
uses represented weights corresponding to `(h, h*b, b*b, 0)` in phase,
form, capacity and topology order. The phase and topology contributions
vanish. A reads a positive form difference and a negative capacity
difference. Their weighted contributions are about +0.00139616464 and
−0.17257899820. C reads the reversed differences. Expect opposite
represented pressures with `p_A = -0.17118283355861502` and rates near
(−0.6847313342, +0.1779939821). Refresh alone should move neither form.
After the segment expect (0.2894085832, 0.4048721706), with A alone
below 3/8. Retaining pressures (1/32, 1/128) instead predicts
(0.390625, 0.3836383416), both above. Compare each endpoint with the
ordered binary64 Euler operations on the two represented inputs.

For fixed positive capacities define `J = x_A/nu_A + x_C/nu_C`. During
unclipped, unforced ideal held flow its derivative is `p_A + p_C`.
Opposite pressures therefore preserve J. It is the degree-one case of the
weighted sum `sum_i d_i*x_i/nu_i` that the form channel conserves in the
[diffusion theorem](../TNFR_DIFFUSION_STABILITY_THEOREM.md#ideal-real-arithmetic-theorem);
on a single edge every channel of the native mixture is antisymmetric, so
fresh pressures are opposite as well. At entry J exceeds the joint
floor value `(3/8)*(1/nu_A + 1/nu_C)` by about 0.0073312228.
Both forms strictly below the floor would contradict this reserve.
For the stored control the predicted ideal increment in J is 5/1024.
Evaluate each represented balance using exact rational readings of the
floats. At these magnitudes multiplication by 4 or 1/8 is exact. The
two endpoint sums can each round by at most half an ULP, here `2^-55`.
Only C's refreshed rate can also round, by at most `2^-56`. The weighted
error is therefore at most `2^-55/4 + (2^-55 + 2^-56/8)/nu_C`, less
than `3.54e-17` in either arm. Require this bound and a positive reserve.
The refreshed row has a negative A rate, outside the preceding held
Emission (AL) realization. Both positive rates and both forms strictly
below 3/8 are required for another upward floor entry.

**Observed result.** The [paired test](../../tests/operators/test_floor_pair_native_pressure_refresh.py)
reconstructed the cut, invoked `default_compute_delta_nfr` exactly once
on the refresh copy and verified its effective weights. With CPython 3.13.6,
NumPy 2.5.3 and the default vectorized policy, the [fused pressure kernel](../../src/tnfr/dynamics/fused_dnfr.py)
reads one unit neighbor per row. At A the two represented contributions
are +0.0013961646436412786 and −0.1725789982022563. Their rounded sum is
`-3083755781707217 / 2^54`. C receives its exact opposite. Neither form
moved during the read. The common initial forms were (0.375, 0.3826229228837591).

| Pressure at segment start | Represented rates (A, C) | Final forms (A, C) | Strictly below 3/8 |
| --- | --- | --- | --- |
| Stored | +0.125, +0.008123349498226358 | 0.390625, 0.3836383415710374 | Neither |
| Recalculated | −0.6847313342344601, +0.17799398209194772 | 0.2894085832206925, 0.40487217064525255 | A alone |

Both segments certified one unclipped, unforced Euler step to the same
clock. The initial weighted reserve was `68661185317543 / 9365584325942408`.
The refreshed endpoint changed J by −4.92449e-18. The control gained
5/1024 with a rounding error of −1.41809e-17. Both errors lie within the
bound above. Each node retained its operator word, activation count and
waits. The executor recorded zero point events and zero internal refreshes.

Reading the neighbor again breaks the individual lower bound from
[section 20](#closed-pair-floor-invariant) once signed nodal flow is
allowed. A has the larger capacity, so it loses more form than C gains.
Dividing each form change by its own capacity exposes their ideal
cancellation. A joint return below the floor requires a mechanism that
can spend that weighted reserve. The endpoint supplies neither the two
required forms nor two positive rates. This experiment dates the read
and both endpoints externally. It establishes no autonomous visit time
or operator realization for the negative row. The rounding bound applies
to this interval.

The local pre-evaluation Git blobs for the protocol and the test are
`aa8e75d9a3e73aafa2be63ee8dd1c274678700c5` and
`3edba659aea107fd945578041800c6cbaa89c2d8`, respectively.

<a id="sense-index-and-point-visit-balance"></a>
## 22. Can a measured Sense Index change what a native visit does?

**Prospective comparison.** Reconstruct the [restored pair](#native-pressure-and-floor-return)
once at the cut **before** signed flow. Make two detached copies from that
state. Use the same [runtime preparation](../../src/tnfr/dynamics/runtime.py)
on each, with one worker and the default pressure callback. Only the fresh
arm requests an in-place Sense Index measurement. Use the original node
order (A,C), seed 43, graph-local jitter progress, unit edge, aligned phases,
hard chart and strict grammar in raise mode. Keep the clock fixed at
`3597771661638627 / 2^51`. Offer one ordinary native batch to each copy.
Stop at the return or first refusal. The budget is one reconstruction,
two preparations and at most four point dispatches, with no integration,
new clock, retries or seed selection. Retain the reached prefix and any
unavailable observations on a discrepancy.

**Predictions at selection.** The two preparations should produce the same
pressures `(-P,+P)`, where `P = 3083755781707217 / 2^54`. The stored
indices are (1,1). The [fresh index](../../src/tnfr/metrics/sense_index.py)
weights relative capacity, phase alignment and the complement of normalized
pressure magnitude. Here alignment is one and both pressure magnitudes
equal the maximum. With the weights of section 21, the fresh index reduces
to `h*(nu_i/4) + h*b`. Predict (0.9417004454081352, 0.3803356071309665).
Forms and capacities should agree across preparations. Derived caches
may differ. The [default selector](../../src/tnfr/dynamics/selectors.py)
prepares the choices before dispatch. A's Emission (AL) wait goes from
two to three, exceeding its limit of two. C's waits reach one for AL and
two for Reception (EN), so its request uses the selector. With stored
index one, C should request Coherence (IL). With its fresh index between
0.25 and 0.5 and normalized pressure one above 0.133, expect Transition
(NAV). Neither request requires resolving a tie. Given their nonempty
words, zero debt and admitted node state, expect the incremental grammar
to admit all four requests. Record request, admission and return separately.

**Prediction at dispatch.** A's point AL adds 1/32 to its form without
changing its pressure. C's two possible actions leave both forms fixed.
Hence the forms after either visit should be `(13/32, 3446360905845415/2^53)`.
Writing the reserve as `R = (x_A-3/8)/nu_A + (x_C-3/8)/nu_C`, its only
jump should be exactly 1/128, from about 0.00733122 to 0.01514372.
The sum of pressures starts at zero and should remain zero after A acts.
At C, IL halves P, giving a sum of `-P/2`. The [point NAV](../../src/tnfr/operators/__init__.py)
uses its configured half mix toward positive capacity and a bounded draw.
Its deterministic center is `P/2 + nu_C/2`, about 0.605486. For every
admitted draw in `[-1/(8*pi), 1/(8*pi)]`, the returned sum should lie
strictly between 0.3945 and 0.4741, including binary64 rounding.
For C at offset one, its first [seeded draw](../../src/tnfr/operators/jitter.py)
predicts +0.033065924148704705, a C pressure of 0.6385517088144991 and
a sum of about +0.4673688753. Only NAV should advance jitter progress.
Check both nodes' forms and pressures on each side of each dispatch,
including the common AL jump. The sum predicts the subsequent slope of R
only under ideal unforced, unclipped flow at fixed capacity with the
returned pressures held.

**Observed result.** The [matched native visits](../../tests/operators/test_floor_pair_native_sense_visit.py)
gave the following results with CPython 3.13.6 and NumPy 2.5.3. In both
copies the pressure read produced exactly `(-P,+P)`. A's lag forced AL.
C made one selector request from its prepared inputs. All four requests
were admitted by the incremental grammar and returned as requested.

| Sense Index used | C's index at selection | Operator returned at C | C pressure after dispatch | Sum of pair pressures |
| --- | ---: | --- | ---: | ---: |
| Stored | 1 | Coherence (IL) | +0.08559141677930751 | −0.08559141677930751 |
| Fresh | 0.3803356071309665 | Transition (NAV) | +0.6385517088144991 | +0.46736887525588405 |

The form and pressure traces identify two separate effects. AL raised
A from 3/8 to 13/32 and left the pressures opposite. The reserve rose
by exactly 1/128 in both arms. C retained its form 0.3826229228837591
through both possible dispatches. At C the fresh arm consumed exactly
one jitter draw of +0.033065924148704705. The other arm consumed none.
The amplitude bound above makes the positive sign independent of the
particular draw for this state. Capacities, phases, edge and clock
were unchanged through the visits.

Thus the two returned pairs have identical forms and identical positive
reserves, but opposite signs for the subsequent ideal held-flow slope
of the reserve. Whether the index was remeasured changed the free
node's operator and hence a collective prediction. C already exceeds
3/8 and its own rate is positive in both branches, so even the negative
sum in the IL branch cannot restore the joint floor entry on these
held rows. No elapsed flow,
spontaneous choice of measurement policy or autonomous timing was
observed in this comparison.

The local pre-evaluation source manifest is Git blob
`937d24e48048d04bf35dbe66607f3ac625a69b61` over base
`f24cb5acfd9bc7013fc819adddbdecbebcba2e08`. It binds the protocol
`f497cdb137438bddaac82e2c40ee92933c01a625`, the test
`64a5bec3f63c017fc2205efded433b3b7916a637` and the working sources
and operator-test dependencies that differed from the base.

<a id="operator-choice-retained-in-pair-form"></a>
## 23. When does C's operator choice survive a pressure read?

**Result.** At the [two measured returns](#sense-index-and-point-visit-balance),
a pressure read gives the same answer in both branches. If their returned
pressures act for positive time first, C acquires a form difference. The
next read then distinguishes the branches. A capacity-weighted sum retains
that difference through any later sequence of ideal opposite-pressure
intervals while the stated premises hold.

**What the read consumes.** Write `a=13/32`, `c=3446360905845415/2^53`
for the common forms and `4,V` for the capacities, with
`V=1170698040742801/2^50`. Both branches have A pressure `-P` from
section 22. Write `q_I=P/2` for the pressure returned by Coherence (IL)
on C and `q_N` for the pressure returned by Transition (NAV). The full
rounded jitter range gives `0.56569 < q_N < 0.64528`, with a measured
value of 0.6385517088144991. Let `k,b` be the effective form and capacity
weights from [section 21](#native-pressure-and-floor-return). On this
unit edge with aligned phases the ideal pressure read at A is
`F(x_A,x_C)=k*(x_C-x_A)+b*(V-4)`, and C reads its opposite. The
[native callback](../../src/tnfr/dynamics/dnfr.py) consumes the current
forms, capacities and phases on their support. The differing words, jitter
progress, stored indices and outgoing pressures do not enter this mixture.
Evaluated immediately after the common point Emission (AL), the represented
read gives (−0.1769063789465325, +0.1769063789465325) in both branches.
The read leaves both forms intact. Holding these newly read pressures
for the same duration would also give identical form trajectories.

**Let the returned pressures act first.** Hold pressure, phase, capacities
and support fixed for elapsed time `t`, with zero forcing, no intervening
event and inactive projection. Then in branch `s` the exact real solution
from the represented inputs is `x_A=a-4*P*t`, `x_C=c+V*q_s*t`. Use
`delta` for NAV minus IL, and `R=(x_A-3/8)/4+(x_C-3/8)/V`. Substitution
in the nodal row and in the read gives

```text
delta x_A = 0                     delta x_C = t*V*(q_N-q_I)
delta R   = t*(q_N-q_I)           delta F   = k*delta x_C
```

The C pressure contrast on reread is `-delta F`. The reserve contrast
per unit elapsed time is between 0.48010 and 0.55969 for every admitted
draw. A common interior domain for both branches and all draws is
`0 <= t < min((1+a)/(4*P), (1-c)/(V*q_max))`, where `q_max` is the
rounded NAV center plus its maximum jitter, rounded as in dispatch.
The C upper rail sets this limit at about 0.920155. For any positive
time inside it the ideal form and reread pressure contrasts are strict.

At the reread each branch again has opposite pressures, though the two
branches can read different magnitudes. Between subsequent reads
`dR/dt=p_A+p_C=0` whenever the pressures stay opposite. The read has
zero form jump. Thus each reserve, and their difference, stays fixed
through every finite sequence of such ideal intervals with the same
positive capacities, inactive rails and no other writes. Even if only
the forms are observed, their weighted sum then distinguishes the two
prepared histories. R alone does not identify an arbitrary operator
history or predict the next admissible word.

**Resolution of the implemented arithmetic.** The following is a scalar
calculation from the recorded successors. Write `fl` for binary64 rounding
to nearest, ties to even. One unclipped [Euler step](../../src/tnfr/dynamics/_euler_kernel.py)
gives `fl(x + fl(t * fl(nu*p)))`. On this single ordinary unit edge the
[neighbor reduction](../../src/tnfr/mathematics/_neighbor_differences.py)
and [fused sum](../../src/tnfr/dynamics/fused_dnfr.py) read A as
`fl(fl(k*fl(x_C-x_A)) + fl(b*fl(V-4)))`. The time 1/8 is exactly
representable from the previous stop clock. At that duration the two
calculations give the following values, with A at 0.3206585832206925.

| Quantity after 1/8 | IL at C | NAV at C, recorded draw |
| --- | ---: | ---: |
| C form at the read | 0.39374754676450585 | 0.4656177821379966 |
| A pressure on reread | −0.15919250219589276 | −0.14602922046147718 |

The represented reserve difference is 0.06912003650439891. Both the
C update and the subsequent A read are monotone in the returned C
pressure at this duration. Evaluating the lower jitter endpoint already
gives a C form of 0.4561486002961051 and an A read of −0.1477635338073495,
strictly above their IL values. At 1/8 the scaling of the rounded rates
is exact and the two form sums each round by at most `2^-55`. The error in
the form contrast is at most `2^-54 + (2^-54+2^-57)/8 < 6.34e-17`,
including both rate roundings. At the earlier clock's first *exactly
spaced* later binary64 timestamp (`t=2^-52`), IL still leaves C at its
initial represented form. Every NAV draw moves it up by two or three
form ULPs. The reread A pressures then differ by one pressure ULP.
These one-step checks give no accumulated roundoff bound for later reads.

C's operator choice set its outgoing pressure at the visit. The
signed nodal flow writes it into form, and the next native pressure read
senses it across the edge. A [runtime step](../../src/tnfr/dynamics/runtime.py)
also performs clamps, phase coordination and capacity adaptation after
integration. This derivation uses the stated fixed-coordinate law and
the evidence already recorded in section 22. The numerical examples use
supplied durations and evaluate the arithmetic without running a new
trajectory. A's negative rate still needs an
[operator realization](../OPERATOR_MECHANISMS.md#continuous-operator-realization-audit).

<a id="reception-emission-signed-transport"></a>
## 24. Can Reception sustain A's descent while C emits?

**Result.** On the closed edge from [section 23](#operator-choice-retained-in-pair-form),
Reception (EN) can initially lower A's EPI. No finite composition of the
prepared EN and positive Emission (AL) maps can reproduce the two signed
rows through time 1/8. A's predicted endpoint is below the initial EPI of
*either* member. The actual rounded EN map preserves that initial minimum.

**Where the directions separate.** Keep the forms `a=13/32` and
`c=3446360905845415/2^53`, capacity pair `(4,V)`, pressure pair
`(-P,q)`, and the same phases, edge, hard chart, zero forcing and clock.
The candidate must account for the whole interval of the two unprojected
rows `x_A=a-4Pt` and `x_C=c+Vqt`. With `D=a-c>0`, the forms meet at
`t_equal=D/(4P+Vq)`. Later, A reaches the smaller *initial* form c at
`t_min=D/(4P)=212813791393113/6167511563414434`, about 0.03450562.

| C pressure inherited from the visit | Elapsed time to equal forms |
| --- | ---: |
| Coherence (IL) | 0.03053666 |
| Transition (NAV), recorded draw | 0.01751854 |
| NAV, all admitted draws | between 0.01742820 and 0.01856108 |

At the cut C is A's sole source. In ideal arithmetic EN changes A by
`k*(x_C-x_A)`, with the prepared `k=1/(pi+1)` to binary64 precision.
The increment is negative before equality, zero there and positive
afterwards. Even a hypothetical continuous EN row
`x'_A=lambda(t)*(x_C-x_A)` would require
`lambda(t)=4P/(D-(4P+Vq)*t)`. It diverges at equality and would have
to change sign afterwards. A finite nonnegative mixing rate cannot
carry the required row through the crossing.

For the actual point maps, offering EN at A first would give
0.40054517118353933 at the same clock. That single drop equals roughly
0.00833148 time units of A's signed flow. Offering the configured point
AL at C adds 1/32, equivalent to about 0.35113547 units of C's IL-branch
flow or 0.04706617 for the recorded NAV branch (0.04657 to 0.05313
across the admitted draws). These are different
elapsed times inferred from the two jumps. Reversing the point order
raises C to 0.4138729228837591 first, so EN would then *raise* A to
0.4080905776524526. Neither order supplies the continuous time or the
history of the two rows.

**A floor for arbitrary finite compositions.** In ideal arithmetic any
convex EN stays above or at the smaller initial form as long as its inputs
do, and a positive AL can only raise its target before upper projection.
For the [implemented scalar blend](../../src/tnfr/operators/_neighbor_epi_kernel.py),
let `fl` denote round-to-nearest, ties-to-even, and set
`F(x,y)=fl(fl((1-k)*x)+fl(k*y))`. Both represented coefficients are
nonnegative and the one-neighbor mean returns y. Each product, their
rounded sum and the hard projection are monotone. By the
[corner argument](#rounded-reception-corner) it suffices to check
the corner (c,c) for the actual gain. The two rounded products are
`5228453403807585/2^54` and `6657073631532981/2^56`. Their exact sum
is `c+2^-56`, one quarter of the spacing at c, so `F(c,c)=c`.
Thus both forms stay in [c,1] by induction through any finite sequence
of these maps in either order. This proof also allows pressure-only
point IL or NAV and any separately admissible, nondecreasing AL episode.
It makes no blanket assumption that every equal-input corner is fixed.
The section 23 single-step A endpoint at 1/8 is 0.3206585832206925,
about 0.06196 below c. This one endpoint excludes the entire candidate
sequence family for the claimed transport. Direct calls to the scalar
EN mean and blend and the [AL proposal](../../src/tnfr/operators/al_sha_stage_proposals.py)
verified the corner and both point orders above. The comparison uses
the recorded inputs and requires no new trajectory.

**Admission and occurrence.** A passes the configured signed bounds for
public EN. Its form 0.40625 is below 0.9 and its pressure −0.17118 is
below +0.15.
These [local checks](../../src/tnfr/operators/preconditions/reception.py)
do not select a visit. At the measured return the AL waits are (0,1)
and EN waits (2,2). One ordinary visit with the returned indices and
no reread would increment these to (1,2) and (3,3), respectively.
Neither lag exceeds its limit. The default selector would request IL
at A in both branches and IL or NAV at C. The EN-at-A and AL-at-C
calculation above deliberately grants the proposed requests at the cut.
If the first visit returns those IL/IL or IL/NAV choices, a second
supplied visit would advance the AL waits to (2,3) and EN waits to
(4,4). The [lag rules](../../src/tnfr/dynamics/selectors.py) would now
request EN at A and AL at C, but the first IL at A would already have
halved its pressure. Reaching the desired labels later changes the
state they act on. Each admitted point dispatch appends operator
history at fixed time.

For a [finite-duration AL](../../src/tnfr/operators/emission_episode.py),
C's own rate is positive and its form stays below the prepared latent
ceiling of 1/2 through 1/8 across the jitter range. Targeting only C
leaves A's nonzero row without an owner. Including A violates the
positive target-rate rule. An intervening EN jump cannot repair this
admission and would change the word. The obstruction concerns transport
from the current neighbor with the stated maps. Explaining A's descent
past the minimum needs a source of lower form or a mechanism capable of
lowering the minimum itself. A mechanism that also changes capacity or
pressure requires a new complete law and a fresh check of the reserve.

<a id="finite-duration-contraction-on-the-pair"></a>
## 25. Can Contraction lower A while C emits on the same clock?

**Conditional result.** Contraction (NUL) at A can carry the form below the
initial minimum of the pair and below the floor of 3/8. On the same interval
positive Emission (AL) at C can retain a measurable difference between its
two prior operators. The result concerns the two prepared NFRs from
[section 22](#sense-index-and-point-visit-balance). It assumes an immediate
joint start and continuous motion along NUL's ideal scaling family. The
ordinary selector and the current episode executor supply neither premise.

**From a point action to elapsed time.** Take the positive scalar form,
edge-aware branch of the [NUL point proposal](../../src/tnfr/operators/_scale_operator_kernel.py)
with inactive hard projection. At A write `(x,u,p)=(a,4,-P)`. The ideal
action of a factor s is `M_s(x,u,p)=(s*x,s*u,p/s)` for `0<s<1`.
As shown in the [contraction analysis](../NUL_SYNTHESIS.md#retained-synthesis-concentration),
the product `r=u*p` is invariant. Here `r=-4*P<0`. Impose the orbit
at *every* time, the unforced nodal row and the original structural clock.
The form must then satisfy `a*s'(t)=r`, with `s(0)=1`. This determines
the full triple on the positive branch.

```text
s(t) = 1 + r*t/a
x_A(t) = a + r*t       u_A(t) = 4*s(t)       p_A(t) = -P/s(t)
T = a*(1-f)/(4*P)      when s(T) = f
```

On any partition, the next duration h beginning at t uses the factor
`s(t+h)/s(t)`, since its starting form is now `a*s(t)` and its rate
is still r. Multiplying the factors recovers the single-interval triple.
The zero-time limit is the identity and contributes no NUL occurrence.
The timing is unique under the orbit premise. For example, requiring only
the two endpoints would leave undetermined how capacity varies between
them, even if pressure varies reciprocally to keep the same form rate.

Use the [configured NUL factor](../../src/tnfr/constants/canonical.py)
`f=518151819521135/2^49` (about 0.92042253). This gives
`T=582375740702301/12335023126828868`, about 0.04721319 time units.
A passes the initial smaller form c at 0.03450562 and the floor at
0.04563834. It ends at form 0.37392165 and capacity 3.68169011.
Throughout the interval its capacity exceeds 0.1, its form exceeds 0.1
and its density proxy `|p_A|/x_A=P/(a*s(t)^2)` stays below 0.50, inside
the [point NUL admission bounds](../../src/tnfr/operators/preconditions/__init__.py).
These bounds permit descent from the specified state. They supply no start.

**What the other member retains.** Hold the unit edge, zero phases and
zero forcing of [section 23](#operator-choice-retained-in-pair-form).
During the interval keep C's capacity V and its outgoing pressure q
fixed, with no refresh or intervening visit. Then `x_C=c+V*q*t`.
C starts above 3/8 and stays below the strict AL ceiling of 1/2 even
at the largest allowed NAV pressure. Only A reaches the floor. The
effective AL gain is `V*q*T`, about 0.00420183 for Coherence (IL) and
0.03134761 for the recorded Transition (NAV). Even the latter differs
from the configured *point* AL gain of 1/32.

With `m=3/8`, the reserve now uses A's changing capacity.

```text
R(t) = (x_A(t)-m)/(4*s(t)) + (x_C(t)-m)/V
R(t)-R(0) = (m/4)*(1-1/s(t)) + q*t
F_A(t) = k*(x_C(t)-x_A(t)) + b*(V-4*s(t))       F_C(t) = -F_A(t)
```

Here F is the ideal evaluation of the next native pressure read using
the represented form and capacity weights k and b of section 23. During
contraction the changing denominator contributes to the reserve rate.
Starting from the common `R(0)=0.01514372`, the reserve falls for IL and
rises for every admitted NAV draw at the common endpoint. The table
evaluates the ideal expressions from the recorded binary64 inputs.

| Previous operator at C | C form at T | Reserve at T | A pressure on reread |
| --- | ---: | ---: | ---: |
| IL | 0.38682475 | 0.01107937 | −0.15165843 |
| NAV, recorded draw | 0.41397054 | 0.03718639 | −0.14668658 |
| NAV, bounds over admitted draws | [0.41039397, 0.41430058] | [0.03374668, 0.03750380] | [−0.14734165, −0.14662613] |

In both histories A follows the same orbit. Subtracting the IL result
from NAV therefore gives `delta R=t*(q_N-q_I)` and
`delta F_A=k*V*t*(q_N-q_I)`. Both are positive for every positive t
through T and every admitted draw. Both histories produce the same
pressure signs but distinct magnitudes. After this read, holding
capacities fixed at their endpoints and pressures opposite conserves
each reserve during subsequent ideal, unforced, unclipped flow.

**Which parts the engine represents.** A direct evaluation of the shared
point proposal at the recorded input gives
`(0.3739216521844588,3.6816901138162095,-0.1859828809776471)`.
The stored capacity and pressure have an exact product exceeding r by
about `2.69e-17`, even though their binary64 product rounds back to r.
Two equal ideal durations use first `g=(1+f)/2` and then `f/g`. Feeding
their individually rounded gains to the same kernel changes the final
form, capacity and pressure by `(+2^-54,0,-2^-55)` relative to one point
application. Two actual point dispatches would also record two occurrences.

The exact T is non-dyadic. From the measured clock
`t0=3597771661638627/2^51`, adding the nearest binary64 duration and
subtracting t0 gives back a duration larger than the one supplied by
`3/2^57`. Thus the represented stop differs from the exact sum of the
start and the supplied duration. This violates the [AL episode's final
clock equality](../../src/tnfr/operators/emission_episode.py).
The nearest binary64 *stop* gives a recoverable duration
`53157321673599/2^50`, about `1.77e-17` longer than T. The ideal A triple
at that duration rounds to the same three point values on this input.
The distinction matters when a contract requires the exact level and
duration together.

At the cut the nonempty words and zero debt permit a supplied point NUL
at A and AL at C. The [ordinary selector](../../src/tnfr/dynamics/selectors.py)
would request IL at A and IL or NAV at C on the next visit with the
returned indices. Point NUL commits its densification and history at
fixed time. The [AL episode executor](../../src/tnfr/operators/emission_episode.py)
requires held capacities and pressures and an owner for every moving form
row. Targeting C alone leaves A unowned. Adding A violates its positive-rate
condition. Autonomous entry, a joint clock convention and one admitted
lifecycle per participant remain open.
The calculation used the recorded cut and scalar kernels, with no new
graph trajectory.

<a id="contraction-emission-joint-onset"></a>
## 26. Can the pair recognize an occasion for Contraction and Emission?

The default native selector cannot request Contraction (NUL) on this
path. The recorded pair does exhibit a change that could distinguish an
occasion for two complementary actions. A point Emission (AL) reverses
which member has the larger EPI. At the end of the visit the larger member
has a negative form rate and the smaller member has a positive one. This
criterion distinguishes two recorded visits on the same edge and at the
same clock. Its detection by a member and its authority to start a joint
episode are open.

**What can make a request.** In the [recorded visit](#sense-index-and-point-visit-balance)
the caller offered a batch after a pressure read. In an ordinary
[runtime step](../../src/tnfr/dynamics/runtime.py) the caller can open a
batch before integration. The [default selector](../../src/tnfr/dynamics/selectors.py)
uses the stored Sense Index and the magnitude of local pressure normalized
by the population maximum. Its five base choices are IL, OZ, ZHIR, NAV and
RA. A due wait can force AL or EN, with AL first. In the prepared strict
grammar mode an inadmissible request can fail, and a Mutation (ZHIR)
request can be withheld or replaced by Coherence (IL) under the mutation
policy. None of those steps can introduce NUL. This exclusion holds across
inputs to this built-in policy. In section 22 the observed requests were
AL at A and IL or Transition (NAV) at C. On *another* supplied visit from
the returns, without a fresh read, section 24 predicts IL at A in both cases.

| Other possible source | What it reads or supplies at this cut |
| --- | --- |
| [Dissonance grammar fragment](../../src/tnfr/operators/grammar_canon.py) | OZ has two named continuations, ZHIR and NUL. The [named words](../../src/tnfr/operators/named_words.py) fix their words in advance. Incremental grammar checks an incoming request. NUL is outside the U4b transformer set and requires no prior OZ. The U4a handlers are IL and THOL. |
| [Bifurcation suggestions](../../src/tnfr/dynamics/bifurcation.py) | An absent or false readiness flag yields an empty list. With the flag true at either node, its capacity exceeds 0.5, its form is below 0.5 and its degree is one. The defaults yield the same ordered list (ZHIR, NUL, IL) there. [OZ metrics](../../src/tnfr/operators/metrics_basic.py) report this list. Selection of a branch and an AL request for the peer would require additional decisions. |
| [Homeostasis controller](../../src/tnfr/dynamics/homeostasis.py) | A call for one member samples its signed form, capacity and pressure. At A, form 0.40625 is in the default band [0.4,0.8] and capacity 4 exceeds 1.2, selecting Silence (SHA). At C, form 0.38262 is below 0.4, selecting AL. The sampled pressure also selects IL in the NAV history if execution reaches the pressure check. Each node and call time are supplied. |

For any common ordered EPI band [L,H], the controller's form check selects
NUL at A and AL at C exactly when `c<L<=H<a`. Before A's point AL the
ordering was reversed, so no such band could then assign those roles.
At the return any successful band would have width below 0.02362708.
A band chosen from these endpoints would encode the desired requests.

**A candidate independent of the stopping level.** On the closed edge,
equality of the two forms already has an operator meaning. It is where
the ideal one-neighbor Reception (EN) increment changes sign. Consider
a completed batch with one point AL that raises member i past its peer j.
The proposed rule on this positive-form branch has two checks.

1. Immediately before the jump require `x_i < x_j` and immediately after
   require `x_i > x_j`. Require that this order persists to batch return.
2. At the successful return require `r_i=nu_i*p_i < 0 < r_j=nu_j*p_j`
   from the outgoing stored coordinates. Require both point operators'
   own grammar and state admission. Mark one candidate onset for NUL at
   i and AL at j. A tie, an incomplete visit or failed admission gives
   no onset under this rule.

The rule is unchanged by swapping the node names. It uses the direction
of potential motion *before any new motion occurs*. Write `D=x_i-x_j`.
At the return, `D>0` and the two proposed rows give
`d(D^2/2)/dt = D*(r_i-r_j)<0` initially. This motivates the orientation.
It cannot uniquely select NUL since EN can also lower the larger form
initially. Section 25 supplies the independent argument for NUL's greater
range. Neither the chosen floor nor the final contraction time enters
the proposed detection rule.

| Retained boundary on the A–C edge | Did the emitter overtake? | Outgoing rates | Candidate |
| --- | --- | --- | --- |
| [Section 19](#floor-visit-restores-pair-order), after IL at A and AL at C | C rose from 0.35137292 to 0.38262292 past A at 0.375 | Both positive, with pressures +1/32 at A and +1/128 at C. | Withhold |
| [Section 21](#native-pressure-and-floor-return), pressure read alone | Neither form moved | A has negative and C positive pressure. | Withhold |
| [Section 22](#sense-index-and-point-visit-balance), AL at A and IL or NAV at C | A rose from 0.375 to 0.40625 past C at 0.38262292 | Negative at A, positive at C in both returns, including the full admitted NAV pressure range. | NUL at A, AL at C |

A matched scalar control keeps section 22's starting forms, capacities,
prepared choices and pressure signs. Reducing only the positive point AL
gain from 1/32 to 1/256 gives A the exact form 0.37890625, still below C.
The candidate then withholds both requests. This is a prediction of the
rule at that controlled jump. The historical rows in the table are prior
evidence, and their NUL/AL labels in the last column are deductions.

The tendency to reduce the gap is local in time. On the ideal orbit of
[section 25](#finite-duration-contraction-on-the-pair), the initial gap
is 0.02362708. At the configured stop its absolute value is 0.01290310
after IL and between 0.03647232 and 0.04037892 after NAV. In both cases
the forms have already crossed again. Thus the same entry signal and
initial direction can lead to different net changes in separation.

**Who has the information, and when?** A's point jump occurs before C
executes IL or NAV. Starting at A's dispatch would use C's earlier pressure
`+P` in both arms. Waiting for successful batch completion preserves C's
different outgoing pressures. Both dispatches and the earlier section 19
return share a clock value, so the timestamp cannot identify the required
boundary. The [passive EPI trace](../../src/tnfr/dynamics/native_epi_source.py)
can preserve the before and after forms of both members for an observer.
Section 22 measured the pressures separately. The native selector neither
receives a post-batch crossing notification nor converts that trace into
two new requests. A causal implementation would need a member-accessible
comparison across the jump, delivery of the relevant signs and an agreed
completion boundary that consumes the occasion once. The prospective
joint episode would still need its own execution contract.

<a id="overtaking-information-at-batch-return"></a>
## 27. Can either NFR tell that the EPI order reversed?

**Prospective comparison.** Use the same acquired A–C cut as
[section 22](#sense-index-and-point-visit-balance) and its previously
inspected large-gain outcomes. Those observations did not compare C's
entire node record. Reconstruct the common prefix once. In each of four
detached copies, prepare the same native pressure with one worker. Cross
the two Sense Index policies (stored or freshly measured) with the two
AL gains of [section 26](#contraction-emission-joint-onset). Set the gain
only after pressure and index preparation. Offer exactly one ordinary
native batch per copy, with the historical order, strict grammar, clock,
seed 43 and passive decision and EPI traces. Stop on the first discrepancy.
The budget after reconstruction is four preparations and at most eight
point dispatches. No integration, new visit or pressure refresh after
the measured batch is part of this comparison.

Predict AL at A and IL or NAV at C as in section 22. The large gain
should give A 13/32 and the small gain 97/256. Only the former exceeds
C's unchanged form. Within each index policy compare C's complete node
storage by value, its two waiting counters, the clock and the two shared
selector normalization maxima before and after the batch. Also compare
the actual normalized inputs consumed at C and cached selection maxima.
Predict equality between gains at each boundary, including C's grammar,
physical samples, signed pressure and jitter progress. A's own final
form should distinguish the gains. Its native physical time history
should be empty after either jump. Check the known outgoing signs and
both returned point actions without installing a crossing detector.
A difference in C's declared observation is evidence against the
projected equality and must be identified before interpreting the result.

**Observed result.** All four native visits returned both requested
operators at the original clock. A's AL wait forced its request, and
C's default selection used the stored index in the IL preparations and
the fresh index in the NAV preparations. Within *each* of these two
comparisons the full C record and all additional selected observations
were equal by value between gains, both before the jump and at return.
The forms just before A's dispatch were 0.375 at A and
0.3826229228837591 at C. Only A's dispatch changed either form.

| Gain at A | A form on return | Order on return | C pressure after IL | C pressure after NAV |
| --- | ---: | --- | ---: | ---: |
| 1/32 | 0.40625 | A above C | +0.08559141677930751 | +0.6385517088144991 |
| 1/256 | 0.37890625 | A below C | +0.08559141677930751 | +0.6385517088144991 |

The [matched native execution](../../tests/operators/test_pair_overtaking_local_information.py)
also checked C's own AL and EN waits, which ended at 1 and 2, the
normalizers cached during selection and the maxima recomputed from
the stored values at return. Equality of these observations is between
gains. Comparing IL directly with NAV would change C's pressure, word,
Sense Index and jitter memory. The graph-wide gain itself identifies
the preparation to an observer given the configuration.

**Why C cannot decide from its record.** In the [direct glyph path](../../src/tnfr/operators/__init__.py),
AL reads A's form and boost and writes A. IL reads C's pressure. NAV
reads C's pressure, capacity, policy and jitter input. Neither response
samples A's updated form. Both decisions were prepared before dispatch.
The [shared normalizers](../../src/tnfr/metrics/common.py) consume pressure
and stored acceleration magnitudes. Even a fresh Sense Index in this
preparation uses relative capacity, pressure and phase alignment. None
of these paths delivers A's jump to C. An earlier Reception (EN) had its
own pre-write read, and no further EN occurs during these four visits.

Let the proposed input to C be its entry and return observations defined
above, plus its actual normalized selector inputs. Any function of this
input must give the same answer for the two gains within one pressure
branch. The true crossing answers are opposite. This rules out exact
recognition on this pair of preparations, even if C keeps both local
records. It leaves open controllers receiving a new incident read.

**What A can infer.** Its own EPI separates the two gains. On this fixed
preparation the default homeostatic cutoff 0.4 would even separate the
two outcomes from A's form alone. This identifies the crossing *if the
reference C form, or its position between the two endpoints, is already
known*. Point AL reads no such reference. The [native history cleanup](../../src/tnfr/dynamics/_operator_form_history.py)
invalidates existing timed form samples after a jump. A had no usable
timed form history at either return. The word records a point AL in both.

A's incoming pressure does contain peer information. With form m and
capacity 4 at A, the ideal native read is `p_A=k*(c-m)+b*(V-4)`
in the notation of section 23. If peer capacity V is independently
known on this aligned unit edge, one can subtract its contribution
and estimate c. For the measured V, inverting the represented read
gives 0.38262292288375915, sufficient to separate the two jumps here.
Without V the mixture admits a specific ambiguity. Compare these
instantaneous preparations under the same ordered binary64 read, with
the same positive AL gain 1/32 at A in both.

| C form c | C capacity V | Represented A pressure before AL | Does A overtake C? |
| ---: | ---: | ---: | --- |
| `3446360905845415/2^53` | `1170698040742801/2^50` | `-3083755781707217/2^54` | Yes |
| `3727835882556071/2^53` | `4240652303469427/2^52` | `-3083755781707217/2^54` | No |

Both C forms exceed A's initial 3/8. Only the second exceeds A's
common final 13/32. Direct scalar evaluation of the two differences,
two weighted products and final sum gives exactly the same represented
pressure. In both preparations A has the largest capacity, aligned
phases and maximal pressure magnitude, so its fresh Sense Index also
agrees. Thus even knowing A's gain and both its own forms, with this
pressure and index, does not generally recover the order. These are
two admissible read inputs. Only the first was acquired by the measured
prefix, and this counterexample makes no claim that every older entry
in A's history matches.

**Minimum additional information and its source.** For C's two
possibilities within a fixed branch, an additional signal must have
at least two distinguishable values. One bit saying whether
`x_A>x_C` at successful return is sufficient *given* the known
strict pre-jump order, C's fixed form and the verified pressure signs.
For an arbitrary prefix the final side alone cannot distinguish a new
crossing from a member that was already ahead. A [Reception read](../../src/tnfr/operators/_reception_kernel.py)
can supply current incident forms when that operator runs. The optional
[batch trace](../../src/tnfr/dynamics/native_epi_source.py) already gives
both sides of the jump to its caller and records whether the batch
completed. It carries no pressure measurement, and the ordinary batch
delivers no crossing bit to either node on return. Reading the same trace
twice would reproduce the same bit. Acting once on a successful crossing
would also require identifying the completed occurrence and remembering
its consumption. The shared timestamp cannot do that. This is an
information bound and a missing delivery law. No mixed episode or
autonomous request was executed.

The local pre-evaluation source manifest is Git blob
`c1fceb9fad41cf86ad9fb0f3e38b00cfc620a379` over base
`f24cb5acfd9bc7013fc819adddbdecbebcba2e08`. It binds the protocol
`42fe2459a9c50b491ac90c6b55c6d8229fd1e0f2`, test
`be1f344d4b3ba5e6bef64af36e75c6181def982b` and working source overlay.

<a id="due-reception-and-return-to-peer"></a>
## 28. Does a due Reception turn the peer's form into a later local response?

**Prospective comparison.** Use one reconstruction of the acquired cut
and the four gain and index preparations of [section 27](#overtaking-information-at-batch-return).
The first visit's results are prior information. In each detached copy,
offer two more ordinary batches with neither a pressure nor a Sense Index
refresh after the initial preparation. Keep node order (A,C), seed 43,
the same unit edge, aligned phases, hard chart, default mixing and strict
grammar. All visits occur at the same represented time. The intermediate
batch should return Coherence (IL) at A and IL or Transition (NAV) at C.
Neither point operation should change either form. On the third visit
the incremented EN waits reach four against a limit of three. A should
receive. C's AL wait reaches three against two and has priority over EN,
so C should emit after A has read it.

**Fixed-emitter control.** Separately initialize two equivalent native
test preparations using the [ordinary pair fixture](../../tests/operators/test_resonance_local_opportunity.py).
At A use form 3/8, capacity 4 and gain 1/32 in both. At C use the two
form/capacity pairs in the final table of section 27. Initialize both
words to AL IL, the kinds to `form`, the stored indices to one, the
pre-read pressures to (1/32,1/128) and the clock to the section 27 cut.
Supply AL waits (2,0) and EN waits (1,1) to the pair. These are fresh
initial conditions, with no claim that the altered C arose from the
historical prefix. Recompute the native pressure once and retain the
stored indices. Require the same initial represented pressure pair
`(-P,+P)` as in section 22. On the stored-index branch IL reads only
pressure, so changing C's capacity to compensate for its changed form
should leave even the shared pressure maxima and A's own record matched
until EN actually reads C.

Write a for A's form after its first AL, c for C's form and g for the
configured AL increment. The sole donor has form c at the third visit.
The binary64 prediction is the rounded EN blend `y=(1-k)*a+k*c`,
with the two products rounded separately and `k=1/(1+pi)` as configured.
Capture the actual direct EN snapshot at dispatch and both nodes' forms
immediately around each write. Predict y below a for the large gain
on the original pair, and above a for the small gain. With a fixed at
13/32 predict y about 0.40054517 and 0.40809058 respectively on the
two C preparations. At the third return C should exceed A in both.
Compare A's entire value record, local waits, clock and shared maxima
across the fixed-emitter controls. Predict that only A's stored form
values differ after EN. The two equal semantic kinds do not encode
which member was ahead.

To distinguish a stored difference from one actually consumed, allow
one more ordinary visit in **each fixed-emitter control only**. At that
visit A should emit by its AL wait, then C should receive by its EN
wait. C should therefore read `y+g` when its own form is `c+g`.
Compare its represented blend with the arithmetic reference that
supplies `a+g` to the same read. That reference drops only the previous
change of A's form and is not an executed alternative history. The
represented difference should have the sign of `y-a`, while the sign
of C's own increment should be opposite to A's earlier EN increment.
Check actual request, grammar, source value, write order and final
forms. After the common historical prefix, the budget is six pressure
preparations, at most 20 batches and 40 point dispatches. No integration,
extra decision, gain search or retry is part of the evaluation. Stop
on the first discrepancy and report its reached scope.

**Observed response at A.** All 20 batches in the
[native Reception comparison](../../tests/operators/test_pair_native_reception_feedback.py)
completed at the original structural time. In all four continuations of
the acquired preparation, the intermediate batch preserved both forms.
On the third visit the waiting rule requested EN at A and AL at C.
Both requests passed the incremental grammar. A's single incoming
neighbor was C, and the recorded pre-write EN mean was exactly C's form
*before* that visit's AL. With the original C at 0.3826229228837591,
A fell from 0.40625 to 0.40054517118353933 for gain 1/32 and rose from
0.37890625 to 0.3798036518438384 for gain 1/256. The IL and NAV
histories gave the same form response within each gain.

**Fixed A and fixed gain.** In the two freshly prepared controls, A's
entire node record, waits, selector maxima and clock were equal just
before its EN. The native pressure read at entry agreed exactly.
The change in C's capacity compensated its pressure contribution at
entry. The EN blend itself consumed the two forms and the same mixing
coefficient. The table gives the sequence with A at 0.40625 before EN.

| C read by A on visit 3 | Change in A from EN | A after EN | C after its AL | A read by C on visit 4 | Change in C from EN |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.38262292 | −0.00570483 | 0.40054517 | 0.41387292 | 0.43179517 | +0.00432738 |
| 0.41387292 | +0.00184058 | 0.40809058 | 0.44512292 | 0.43934058 | −0.00139616 |

C ended visit 3 above A in both controls. A's post-visit node records
differed only in stored EPI. Both words recorded EN, both semantic
kinds were `form`, and neither A stored a source list or usable timed
form samples. The signed increment in the table was measured from the
two dispatch boundaries. A retained a form value that a peer could use.
The measured record supplied no separate mark for the historical crossing.

**Return to C.** At the fourth supplied visit A's AL wait and C's EN
wait forced the same two requests in both controls. A first added 1/32
to the form produced by its EN. C read that resulting value from A and
ended at 0.4182003036280353 or 0.44372675824011787 respectively.
To quantify the part due to A's earlier EN, the arithmetic reference
holds C's input form and both boosts fixed and uses `a+g` in place of
`y+g` as the source. The actual C endpoint differs from that reference
by −0.001377448072184484 in the first case and +0.0004444130088113174
in the second. In ideal arithmetic this contribution equals `k*(y-a)`.
C's *total* EN increment equals `k*(y-c)=-(1-k)*(y-a)`. Its sign alone
would therefore be a poor measure of A's causal contribution.

This closes the overtaking comparison. A relationship between two
current forms changed A through a registered operator, and A's changed
form subsequently contributed to C's response through the same edge.
The caller opened every batch. Waiting counts selected the two
Receptions even when their increments reversed. The demonstrated
return of a form change therefore leaves open what would regenerate
the next occasion to act from the interaction itself.

The local pre-evaluation source manifest is Git blob
`95524a5a8c74861ce4c72d101f68811db404c9f7` over base
`f24cb5acfd9bc7013fc819adddbdecbebcba2e08`. The protocol blob is
`db3220d76684021b4eaad072daa3583653cfb4fc` and the test blob is
`e84be2dcb293e98b585b3449b771b2dce9f6b0a6`.

<a id="peer-recovery-opportunity"></a>
## 29. Can a peer's response open a later occasion for the original member?

Count a return when A actually receives a further decision after its action
opens a response at B, with no second visit, recipient or endpoint supplied
by the caller. Record whether that further decision is local to A or shared
with B. The comparison asks about a prepared pair and a finite causal chain.

**Which laws reach this question?** In the [fresh Dissonance (OZ) rule](#fresh-dissonance-receiver-opportunity),
one committed contribution from a singleton stage can open one decision at a
named receiver. The only executable reply is direct Transition (NAV).
Its local pressure update issues no contribution or subsequent offer. The
[entry](../../src/tnfr/operators/dissonance_selection.py) returns after that
reply or an earlier refusal. Thus every admitted input to this entry has at
most two dispatches and zero receiver-generated return occasions. Both
dispatches share the start clock.

The [first-hit Resonance (RA) rule](#resonance-local-opportunity) determines
one member and a time from the held motion. Its local wait credit changes a
later choice when a visit occurs. The [later floor crossing](#positive-time-floor-visit)
starts another held Emission (AL) by external offer. The local credit
affects selection once a visit begins. The existing
[Reception (EN) return law](../EMISSION_EPISODES.md#reception-return-timing)
can initiate a second held AL from the response at the other endpoint.
It uses the unique neighbor on a closed unit edge. The caller supplies the
first window and the full-recovery policy. The EN stage owns the old and new
form readings, and the entry uses that invocation's reading once.

**Prediction fixed before evaluation.** Start four copies of the same aligned
pair, ordered A then B, at clock zero with form 3/16 on both, capacities
(5/8, 4), pressures (1/256, 1/16) and prepared Coherence (IL) words. Use the
[return preparation](../../tests/operators/test_reception_return_timing.py)
with strict grammar, seed 83, measured Sense Index, no forcing or pressure
refresh, serial binary64 Euler and a single externally supplied duration of
one. Change only the capacity-gap tolerance `eta` of the compatibility rule.
The phase tolerance remains zero. Each arm uses its own fixed policy for the
whole call. This intervention changes the admission of the inter-node
response while preserving the initial state and the first native actions.

Predict an initial AL and the same freely selected RA on A and IL on B
at time one in all arms. RA doubles A's capacity to 5/4 against B's 4.
The relative gap falls from `1-(5/8)/4 = 27/32` to
`1-(5/4)/4 = 11/16`. The compatibility test accepts equality and EN
requires a fresh entry. It follows that **exactly** the represented
tolerances `11/16 <= eta < 27/32` give a crossing at this RA. This
interval follows from the read predicate on these fixed capacities.

| Tolerance | Compatible before and after RA | Predicted EN at B | Next native decision at A |
| --- | --- | --- | --- |
| Binary64 predecessor of 11/16 | No, no | None | None |
| 11/16 | No, yes | From A | At 1531/1024 |
| Binary64 predecessor of 27/32 | No, yes | From A | At 1531/1024 |
| 27/32 | Yes, yes | None | None |

Before any EN the native batch should end at forms (1285/4096, 7/16).
In the two crossing arms B mixes those values equally, reaching 3077/8192.
Its post-IL pressure is 1/32 and its capacity is four. At held rate 1/8
it first regains its old form after `(7/16-3077/8192)/(1/8) = 507/1024`.
The return law should open one joint native batch at that clock increment.
Predict a free, grammar-admitted RA at A and IL at B. Compatibility already
holds at the second RA and it supplies no further EN. In the other arms the
entry should stop at one with each native wait counted once. The upper
control distinguishes ongoing eligibility from an occurrence.

Reserve one [four-arm comparison](../../tests/operators/test_peer_recovery_opportunity.py)
using the verified local Python 3.13.6. Budget four initial windows, at most
two further windows and two crossing-driven EN stages. End each arm when
the public entry returns. Stop the comparison at the first discrepancy.
The complete-interval claim above is analytical. The execution checks its
four represented boundary cases and the resulting decisions.

**Measured return.** The four cases matched the table in one execution.
All four reached the same held endpoints (389/2048, 7/16), the same two
native actions and the same two forms immediately before the EN decision.
The lower control remained incompatible. The upper control was eligible
on both sides of RA. Both stopped at time one with words IL AL RA on A
and IL AL IL on B. Thus even a permanently open admission test over this
jump was insufficient to create the return.

At the two inside boundaries the stage recorded A as B's source and B's
fall from 7/16 to 3077/8192. The next AL reached 7/16 on B exactly.
At structural time 1531/1024 both members received a free decision.
A returned RA and B returned IL, each with its native lag counts at two.
Their final words were IL AL RA AL RA and IL AL IL EN AL IL. Across all
arms six windows and two crossing-driven EN stages completed. The caller
gave each arm only its initial unit window. The returned occasion included
the original source A in a **joint** batch. Its timing used B's old form
held by the return policy during the call. The choice of full recovery
remains a premise of that policy, as the [partial recovery comparison](../EMISSION_EPISODES.md#reception-recovery-levels)
shows.

**Why the focus changes at this return.** There are two independent
obstacles to repeating this mechanism. The [return entry](../../src/tnfr/operators/reception_return.py)
consumes the reading and ends after one continuation. Even a fresh ordinary
window on the same branch would need a new compatibility crossing to open
another EN by this route. The observed second RA began with capacities
(5/4, 4) and ended with (5/2, 4). Both reads admitted A in each active
arm. Let `q = min(capacities)/max(capacities)`. At the first entry
`q=5/16`, and at the measured return `q=5/8`. The
[aligned-pair invariant](../EMISSION_EPISODES.md#reception-continuation)
applies from that first entry while positive held rates, current Sense
Index, aligned phases, the same selector/factors and the admitted grammar
history persist. Among the reachable actions only RA can change capacity.
On this domain it preserves or increases `q`. Both active tolerances
admit every subsequent `q >= 5/16` in this chart. Extending the clock or
repeating a visit cannot by itself make the edge leave and re-enter.

The reference tolerance also gives a quantitative target for a different
mechanism. Hold B at four and both phases aligned at the measured return.
If A alone retained a fraction `s` of its capacity, with `0 < s <= 1`,
the new ratio would be `5s/8`. To drop below 5/16 and regain eligibility
with one subsequent capacity doubling requires `1/4 <= s < 1/2` in exact
arithmetic. Equality at the upper end still admits the source and produces
no exit. This condition describes the capacity test alone. It supplies
neither the loss nor the occasion for the two actions. A [previous re-entry](../EMISSION_EPISODES.md#reception-reentry)
used externally applied Silence (SHA) and Coherence in a different
preparation. A renewable interaction requires a reachable change that
the members initiate and a fresh response after that change. Acquisition
and persistence of a collective identity require separate evidence.

The local evidence is in `artifacts/peer-recovery-opportunity-20261128/`.
It contains the four raw JUnit observations and the frozen working-source
overlay relative to Git base `f24cb5acfd9bc7013fc819adddbdecbebcba2e08`.
The pre-execution ZIP has SHA-256
`dea5c142863c2618a15d6c673b2c19cd909d72455703f231d2d70ac650812634`.

<a id="changed-form-on-compatible-edge"></a>
## 30. Can the next Resonance open Reception on an already compatible edge?

**Audit of the existing law.** At the [measured recovery](#peer-recovery-opportunity)
B has regained form `b=7/16`. The direct [Resonance (RA)](../../src/tnfr/operators/__init__.py)
on A reads the signed form of B and writes A's own form, capacity and phase
on this path. Its optional telemetry records the neighbor mean used by A.
B then completes its selected Coherence (IL). The
[crossing owner](../../src/tnfr/operators/native_emission_window.py) finds
the edge eligible on both sides and withholds Reception (EN). A trace
can identify A's change. The original law contains no delivery of that
change to B and no corresponding decision by B.

**New constitutive premise for comparison.** During recovery only, let a
completed RA at the original donor notify the original receiver once if
it changes the donor's represented signed form while the sole edge is
already compatible and stays eligible. The [bibliographic distinction](../BIBLIOGRAPHIC_METHODS.md#bibliographic-renewal-on-compatible-edge)
motivates a signal produced by the operator's own action. Its zero is the
form-preserving case of the same RA. This choice introduces no fitted
amplitude threshold. It is a candidate law for this pair. The call retains
the before/after readings across the dispatch, checks the returned RA and
its still-live source form at batch completion, and consumes the occurrence
there. The only actors in the native batch must have freely executed RA
and IL, with no supplementary Mutation. B's ordinary strict EN then reads
the current donor form from the eligible edge. The change opens the EN
occasion; the form itself is the input to the blend. This gives B no
persistent inbox or independent monitor. The original crossing rule still
owns the first EN in both arms. A successful second EN adds no native
visit and advances no time.

**Prospective comparison.** Keep the [section 29 preparation](../../tests/operators/test_peer_recovery_opportunity.py),
binary64 serial Euler, seed 83, strict grammar and a single external
initial AL duration of one. Use capacity tolerance 11/16 and zero phase
tolerance. Keep both aligned phases, the unit edge in A,B order, measured
Sense Index and held pressures. Supply no later visit, recipient or clock.
Compare the default rule with the new delivery enabled. In a third graph
enable delivery and change only the RA mixing gain to the admitted positive
value `2^-60` throughout. This separate specificity control changes the
recovery time. Only the first two arms are a matched interruption.

Let `u` be A's form read on the first EN and `y=(u+b)/2` its result
at B. During recovery B's rate is 1/8, so `d=8*(b-y)`. A's held rate
is 5/1024. Write `v=u+(5/1024)*d` for A at the next RA and `w` for
its value immediately afterwards. In the ordinary pair both RA and EN
mix equally. In the small-gain control the represented RA coefficient
`1-2^-60` rounds to one. The contribution `2^-60*b` is below half
an ulp of A's form at both RA dispatches. The capacity amplification
still reads the same B form and doubles A's capacity each time.

| Arm | u | Recovery delay d | RA jump w−v | Change since first read w−u | B at return after all actions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Delivery interrupted | 1285/4096 | 507/1024 | 127257/2097152 | 132327/2097152 | 7/16 |
| Delivery enabled | 1285/4096 | 507/1024 | 127257/2097152 | 132327/2097152 | 1707751/4194304 |
| Enabled, form-preserving RA | 389/2048 | 507/512 | 0 | 2535/524288 | 7/16 |

At the second native decision predict RA on A and IL on B in all arms.
The two ordinary arms should agree up to completion of that batch, with
`w=790247/2097152`. Only the enabled arm should then record a new EN,
reading `w` and producing `(b+w)/2` at the existing clock. In the last
arm `w=v=102119/524288`: A has grown since the earlier read while the
current RA contributes zero. Expect two native counts on each member in
all arms. Inspecting the returned record again must preserve the graph.

Reserve one serial execution of the [three arms and two contract controls](../../tests/operators/test_changed_resonance_reception.py)
on the verified local Python 3.13.6. The scientific budget is six held
windows, three first receptions and at most one additional EN. Separately
inject a failure after the new EN writes and check restoration of the
first received state. Reject a non-boolean opt-in before the first window.
Stop on the first discrepancy and report its boundary. No third held
window is part of this comparison.

**Measured outcomes.** The three scientific arms completed once and matched
the table. At time 1531/1024 the two matched arms both returned RA at A and
IL at B. A's EPI rose from 331495/1048576 to 790247/2097152 during RA.
Interrupting delivery left B at 7/16. Enabling it added one grammar-admitted
EN at B at that same clock. Its stage identified A as its sole source,
read 790247/2097152 and lowered B from 7/16 to 1707751/4194304. The
extra EN changed B's form by −127257/4194304. The native wait counts
remained two on each node.

With small positive mixing, the second RA completed and A's capacity
again doubled from 5/4 to 5/2. Its represented EPI stayed at 102119/524288
across that RA, even though it had gained 2535/524288 since the first EN
read it. B received no further EN and remained at 7/16 at time 1019/512.
Both withholdings ended with IL on B. Only the delivered arm ended with
IL followed by EN. Reading the reports preserved each endpoint.

**What can continue?** The opt-in relay makes a fresh RA form change
sufficient to open one immediate peer response on this branch. It supplies
the occurrence rule, detects the change at A and lets B consume A's
current form. The comparison establishes neither a rule by which B
independently detects the change nor the acquisition of a renewable
collective identity.

There is a useful stopping condition even for a hypothetical extension.
At the delivered cut B's capacity is 4 and its pressure is 1/64. If its
new EN could initiate the same full-recovery flow again, B would reach
7/16 after another 127257/262144 time units at rate 1/16. This is a
conditional affine calculation. The implemented entry ended at the
second EN. Moreover the capacity ratio has reached 5/8. Under the
[aligned selection conditions](../EMISSION_EPISODES.md#reception-continuation),
a free RA needs a member whose capacity relative to the maximum is below
0.42. Both members exceed that bound. Lag rules can select AL or EN.
Consequently even granting a new recovery window at this cut would not
by itself produce another RA notification under the same selection
conditions. A first renewed response and a self-sustaining sequence
have different causal requirements.

**Verification record.** The injected post-EN failure restored the
post-first-reception state. The last contract control stopped at the
correct pre-window input rejection, but its test expected a different
Python exception type. The corrected assertion checked the canonical
`OperatorPreconditionError` and the unchanged graph in isolation. The
scientific cases were not repeated. The original JUnit record, separate
input-check result and pre-execution source overlay are stored locally
in `artifacts/changed-resonance-reception-20261129/`. The ZIP has SHA-256
`b927cea96463f67f0689a44df78eac90d9470f8a490774e31296623d1622382c` over
Git base `f24cb5acfd9bc7013fc819adddbdecbebcba2e08`.

<a id="receiver-local-resonance-change"></a>
## 31. Can the receiver identify the donor's latest Resonance?

The [second Reception](#changed-form-on-compatible-edge) used a relay which
witnessed Resonance (RA) at A. Consider the instant after A's RA and B's
Coherence (IL) have both returned, before the relay can offer Reception
(EN) to B. Let `u` be A's form read by the first EN, `v` A's form just
before the second RA, and `w` its form immediately afterwards. The event
to identify is `w != v`. Held Emission (AL) can change A between `u` and
`v`. A receiver that sees growth since `u` may therefore attribute it to
the wrong operator.

**Prospective observation.** Compare the entire B node dictionary, B's own
waiting counts, incident edge and physical clock by value. These include
its signed form, stored Sense Index, physical samples, grammar and lineage.
Hold the wall-clock provenance stamp of AL equal across preparations. The
physical clock evolves normally. The observer copies B's state at the
native batch boundary before the existing relay acts. A's internal state,
the batch report and the relay's pending occurrence are outside B's view.
Use the actual returned RA dispatch as an independent label. Additionally
compare the information that an ideal memory of the first EN payload, and
a hypothetical instantaneous reading of `w`, would supply.

**Predictions and budget.** Use the [strict unit pair](../../tests/operators/test_receiver_local_resonance_change.py)
in A,B order, aligned phases, seed 83, serial binary64 Euler, measured
Sense Index, held pressures and no refresh. Capacities start at 5/8 and 4,
B's pressure at 1/16. The only supplied duration is the initial one.
Both members must select RA and IL respectively in each window. The first
EN follows a compatibility crossing. B recovers at its own rate 1/8. The
edge stays eligible through the second RA, with the same delivery policy
enabled in every arm. Compare arms only within a fixed law.

- **Equal donor readings.** Set RA gain `f=2^-54`, EN gain 1/2 and
  `h=2^-55`. Take `u=1009/4096`, `b=1777/4096` for B's recovery target,
  and `a=u-h`. In the first arm A starts at `a-5/2048` with pressure
  `1/256`. In the second arm raise that initial form by `h` and lower its
  pressure by `h`. B starts at `b-1/4` in both. Its first EN should read
  `u`, give `1393/4096`, and time the next window at `d=3/4`. A's first
  held endpoint rounds to `a` in both. A's second held endpoint should
  be `1/4` and `1/4-h`, respectively. The binary64 coefficient `1-f`
  rounds to one. The term `f*b` is between half and one spacing below
  1/4, and smaller than half a spacing above it. Both second RAs should
  return `w=1/4`. Expect a zero jump in the first arm and `+h` in the
  second. Only the second should open EN, reading the same final `w`.
- **Ordinary half mixing.** Set both gains to 1/2. Write `y=7/16`,
  `k=2^-54`, `b=y+k`. Keep A's pressure at `1/256`, and prepare A at
  `y-k-5/2048` or `y-5*k-5/2048`. B starts at `b-1/4`. The first RA
  should give `u=y` or `u=y-2*k` respectively. The first EN rounds to
  `y` in both, timing a return at `d=8*k`. A's held increment at this
  duration rounds out of its form, giving `v=u`. Both RAs should end at
  `w=y` with jumps of zero and `+2*k`. Here a memory of the different
  first payloads could distinguish the histories. Whether the actual B
  state retains that distinction is tested at the pre-delivery cut.

Reserve four histories in that order, eight held windows, four first ENs
and at most two additional ENs. Test literal local equality within each
pair, the predicted native words, endpoints and second deliveries. Stop
at the first discrepancy. The half-mix witness and the matched-payload
witness test distinct scopes. These numerical boundary cases address exact
represented changes. They do not estimate their frequency or establish
robust event discrimination at measurement scale.

**Observed responses.** Both matched comparisons passed in their reserved
execution. Within each pair the complete declared B observations were equal
at preparation, before and after the first EN, and just before any second
EN. Both windows in each history completed a freely selected,
grammar-admitted RA on A and IL on B. The four recoveries reached B's
original form. The second EN occurred once in each changed-source history.

| Fixed RA gain | Second clock | First donor readings in the two histories | Second donor reading in both | Actual second RA jumps | B's final forms, in the same order |
| --- | --- | --- | --- | --- | --- |
| `2^-54` | `7/4` | `1009/4096` in both | `1/4` | `0`, `2^-55` | `1777/4096`, `2801/8192` |
| `1/2` | `1+2^-51` | `7/16`, `7/16-2^-53` | `7/16` | `0`, `2^-53` | `7/16+2^-54`, `7/16` |

In the first comparison, even retaining the exact first donor reading and
being given the current donor form would leave the same data at B. In both
histories the donor gained `15/4096` since that read. Only the second RA
in the second history contributed a represented step to that gain. In that
history B's EN then lowered its EPI by `753/8192`. A one-step distinction
at the source can switch a much larger receiver response because EN mixes
the **current forms**, whose separation already existed. Exact occurrence
under this rule and stability of the resulting interaction under small
perturbations are distinct questions.

**What follows for local information.** A deterministic rule of B's
declared observations must return the same answer on equal inputs. It
therefore cannot recover the correct changed/preserved label throughout
either tested domain. For this binary decision two distinguishable incoming
possibilities suffice and are necessary across each indistinguishable pair.
For example, A could attach an occurrence to its actual returned RA when
its own signed form changes. With the donor, eligible edge, recipient and
completed batch already identified, its presence or absence at that cut is
one bit. Absence is informative only once that batch has closed. The
occurrence expires there after at most one consumption. B would still
require an admitted EN opportunity and the live form to mix. The existing
relay supplies this opportunity from its joint observation. These tests
establish the information requirement; they add no independent notification
mechanism to either node. Recovering the signed size of a jump would ask
more of the signal.

**Where the rounding argument ends.** With one aligned neighbour, no
clipping and real arithmetic, `w=(1-f)*v+f*b` gives
`b-w=(1-f)*(b-v)`. For `0<f<1`, a supplied current reading of `w`
and B's own `b` determine whether RA changed A and the direction. There
is also a sufficient binary64 test at gain 1/2 on this positive chart
when halving both inputs is exact. Then `w` is the rounded midpoint.
If there is a representable number strictly between `w` and `b`, the
case `v=w` is impossible. The exact midpoint from `w` towards `b`
would already lie beyond the midpoint to that intervening number.
Rounding preserves order, so the sign of `w-v` is the sign of `b-w`.
The ordinary-gain witness has adjacent `w,b` and falls outside that
guarantee. A physically meaningful tolerance or an actual way for B to
read `w` before acting would each need a separate premise.

**Verification record.** The two comparisons ran once on the local
Python 3.13.6. The four measured records and the reviewed pre-execution
source are in `artifacts/receiver-local-resonance-change-20261129/`.
The overlay on Git base `f24cb5acfd9bc7013fc819adddbdecbebcba2e08`
has SHA-256 `2385c0f91efccfea59936c3eb9f1cab14acf351be5f33a84e69870023b43f70c`.

<a id="second-reception-form-interval"></a>
## 32. How far can the donor's initial form vary while the receiver still responds?

Fix the [ordinary half-mixing law](#changed-form-on-compatible-edge) and
vary only A's initial signed EPI `x` around 3/16. Track separately whether
B executes a second Reception (EN) and how much that EN changes B's EPI.
Keep node order A,B, one unit edge, zero phases, initial capacities
`(5/8,4)`, prepared pressures `(1/256,1/16)`, B's starting form 3/16
and the authentic preparatory Coherence (IL). Seed 83, serial binary64
Euler, no pressure refresh, episode-interior acceleration and the same
opt-in relay are fixed. Only the initial unit of time is supplied.

**Real-arithmetic reference.** Let `c=5/2048` be A's first held increment,
`b=7/16` B's first held endpoint, and `C=b-c=891/2048`. Write `g=C-x`.
The first Emission (AL) takes A to `a=b-g`. Resonance (RA) mixes A with
B to give `u=b-g/2`. The first EN at B yields `y=b-g/4`. At rate 1/8
B recovers to `b` after `d=2g`. A then has `v=u+(5/1024)d`. The second
RA gives `w=(v+b)/2`, and the second EN gives B `z=(w+b)/2`. Thus on
`0<x<C` the signed donor jump is `w-v=251g/1024` and B's drop is
`b-z=251g/2048`. Both are strictly positive throughout this open interval.

**Which admission law enters the calculation?** Preparation applies
[strict Coherence](../../src/tnfr/operators/preconditions/coherence.py)
at both members, so its default signed threshold requires `x>0`. Both
held episodes check the AL ceiling 1/2 and basal capacity. The free
[native selector](../../src/tnfr/dynamics/selectors.py) uses phase,
capacity and pressure through the measured Sense Index, normalized
pressure and the zero interior acceleration. Varying `x` changes none
of these. The normalized pressure at A is 1/16 then 1/8, the two waiting
counts are below their overrides, and the history before each native
decision ends in AL. Both times the grammar admits A's RA and B's IL.
The [direct glyph dispatcher](../../src/tnfr/operators/__init__.py) enforces
the U3 phase gate and RA form identity. It does not invoke the optional
0.1 magnitude floor of the high-level Resonance validator. All forms
encountered here after AL are positive and both kinds match. B's held
form exceeds the amplification threshold, giving capacities 5/4 and then
5/2 on A. The first RA crosses the compatibility cut at 5/16. The second
stays eligible. Both EN stages admit B's `b` and its post-IL pressure.
No recent destabilizer is present for supplementary Mutation (ZHIR).

**Binary64 domain.** Write `h=2^-54` for the spacing at `b` and `RN`
for rounding to nearest, ties to even. Use the represented flow, the two
[half mixes](../../src/tnfr/operators/_neighbor_epi_kernel.py) and the
[exact recovery checks](../../src/tnfr/operators/reception_return.py)
in their actual order. The first two midpoints and `a=RN(x+c)` increase
monotonically in the non-strict sense. At the least positive input,
`a=c`, `u=901/4096` and `y=2693/8192`. Up to the upper edge all
first EN outputs `y` lie between that value and `b`, on the same grid
of spacing `h`. Consequently `d=8(b-y)` is a multiple of `2^-51`,
at most `891/1024`. Whenever `d>0`, both `d` and `1+d<2` are exactly
representable, and the held B endpoint `y+d/8=b` is exact. The clock
therefore introduces no holes on this slice.

Near the upper boundary let `x=C-j*h`. The represented deficits from
`b`, in units of `h`, follow from the even significand of `b`. A's
recovery increment rounds out of its form at the three shortest admitted
preparations. A zero first EN drop stops the return at time one.

| j | First donor deficit | First B deficit | Pre-second RA donor deficit | Post-second RA donor deficit | Second B drop |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 3 | 2 | 3 | 2 | 1 |
| 5, 4, 3 | 2 | 1 | 2 | 1 | 0 (EN executes) |
| 2 | 1 | 0 | — | — | No second EN |

To exclude internal gaps put `delta=b-u`. At and below the last admitted
initial form, `delta>=2h` and `y<b` by monotonicity of the first two
blends. Since `y>=u`, `d<=8*delta`. Rounding the product `(5/1024)d`
costs at most `h/128`, and rounding its sum with `u` at most `h/2`.
Hence `v<=b-(123/128)*delta+(1/2+1/128)*h`. For `delta>=2h` this
puts `v` below `b-h`; the second rounded midpoint strictly exceeds
`v`, and the relay opens EN. For `delta>=3h` it puts `v` below
`b-2h`. Rounding the two ensuing midpoints gives `w<=b-2h` and
`z<=b-h`. The table and the rejected zero preparation now give the
maximal connected intervals of represented inputs containing 3/16:

- Second EN executes for `0<x<=C-3h`.
- Second EN lowers B's stored form for `0<x<=C-6h`.

**Size of the response.** The donor's recovery endpoint is nondecreasing
with `u`. Adjacent possible binary64 arguments in `[901/4096,b]` have
spacing at least `h/2` and at most `h`. For one such step the rounded
first B midpoint can increase by at most `h`. The resulting decrease
in the rounded donor increment is at most `5h/128+2h/128<h/2`.
The rounded sum `v` and both later rounded midpoints are therefore
nondecreasing. The full response range is bounded sharply by
`0<=b-z<=223641/4194304`, with the maximum attained at the least
positive starting form. A macroscopic interior example is
`1/8<=x<=1/4`. Both endpoints there are exactly dyadic throughout the
calculation, so B's drop stays between `95129/4194304` and
`159385/4194304` inclusive across that entire interval.

**Reserved check.** Use the [six input cases](../../tests/operators/test_reception_return_form_interval.py)
on the local Python 3.13.6. Check zero at preparation, the least positive
input, and `j=6,5,3,2`. At the least positive input predict
`v=235111/1048576`, `w=693863/2097152`, `z=1611367/4194304`.
The four integer cases test both sides of each distinct upper boundary.
Reserve five first windows and at most four return windows. Stop at the
first discrepancy. The interior result follows from the bounds and uses
no sweep or repetition of the earlier 3/16 experiment.

**Observed boundaries.** All six cases matched their predictions. Zero
was refused by preparatory IL. The least positive initial form reached
the second EN at time `1915/1024` and gave B the maximum predicted drop
`223641/4194304`. At `j=6` both the donor's RA increment and the
receiver's EN drop were `h`. At `j=5` and `j=3` the donor still gained
`h`. In both cases the receiving stage read the changed donor and added
EN to B's word, while its EPI remained exactly `7/16`. At `j=2` the
first EN already preserved B's form and the call ended at time one with
`not_downward`. Five first and four recovery windows completed. The
interval and its interior bounds follow from the derivation. The checks
observe the limiting cases directly.

The second interaction thus tolerates finite variation in the donor's
initial form for this prepared pair. Its exact clock throughout that
interval uses B's particular recovery rate of 1/8. A change of receiver
pressure can alter both the level B must recover and that rate. This
coordinate deserves its own test before treating the result as a
neighbourhood of robust interaction in the pair's joint state.

The pre-execution overlay and the individual JUnit records are retained
under `artifacts/second-reception-form-interval-20261129/`. The overlay
on Git base `f24cb5acfd9bc7013fc819adddbdecbebcba2e08` has SHA-256
`12170467be8762db0ef723e7cf9ee974a2ceb13e8f1412d7669da6a279ed8db1`.

<a id="second-reception-pressure-neighbours"></a>
## 33. Does the return survive the two nearest receiver pressures?

**Which graph is being tested?** In the [unit triangle](#selected-resonance-floor-return)
A and C emitted while B remained present. Which neighbour was in phase
with C determined the form entering its Resonance (RA). The
[closed A–C edge](#resonance-waiting-emission) was prepared separately to
isolate the origin of a subsequent Emission (AL). The later
[A–B pair](#peer-recovery-opportunity) isolates a different mechanism.
Reception (EN) on B creates a deficit whose recovery times another native
decision. Its [entry](../../src/tnfr/operators/native_emission_window.py)
requires exactly two nodes on one undirected unit edge. Any transfer to
a triangle must specify the source and receiver among three members.

**Prospective comparison.** Fix the [preceding half-mixing law](#second-reception-form-interval),
both starting forms at 3/16, initial capacities (5/8,4), A pressure
1/256, aligned phases, strict grammar, measured Sense Index, serial
binary64 Euler, seed 83 and no pressure refresh. Keep the first supplied
duration one and enable the changed-RA relay. Vary only the pressure
`p` left on B by preparatory Coherence (IL). The completed ordinary
case at `p=1/16` is the [retained centre](#changed-form-on-compatible-edge).
Use its immediate binary64 predecessor and successor. Spacings on the
two sides of this power of two differ.

In ideal arithmetic let `a=389/2048` and `b=3/16+4p` be the two first
held endpoints. The first RA yields `u=(a+b)/2`, first EN yields
`y=(u+b)/2`, and B's post-IL held rate is `r=2p`. Hence the full
recovery time is `d=(b-a)/(8p)`. If the second native batch occurs,
A's held rate is 5/1024 and B's second EN drop is
`(b-a)*(1-5/(4096p))/8`. At both neighbours these quantities are
positive, with `0.49<d<0.50` and drop between 0.030 and 0.031.
All held forms stay below 1/2. The first and conditional second
normalized pressures at A are `1/(256p)` and `1/(128p)`, both below
0.133. Its two Sense Index values lie between 0.35 and 0.36, and
between 0.47 and 0.48 respectively. Both selector scores lie strictly
between 0.33 and 0.66. B retains maximum pressure and capacity. The
free RA/IL requests, grammar words, zero phase gap and capacity crossing
are therefore stable on this comparison. Any second decision remains a
conditional prediction until a time is actually admitted.

In binary64 write `h=2^-54`. Both first RA outputs round to
`u=1285/4096` and both ENs to `y=3077/8192`. In the lower arm
B's first held sum lies halfway below 7/16 and rounds to that even
endpoint. In the upper arm its endpoint is higher by `h`; the two
successive midpoint mixes round to the same even `u,y` as at centre.
The [return check](../../src/tnfr/operators/reception_return.py)
uses the represented deficit and rate as exact rationals. It requires an
exactly representable duration and absolute clock, then verifies that
one represented AL step would recover B's reference.

| Prepared pressure | Actual first reference predicted | Rate after IL | Exact delay from represented inputs |
| --- | --- | --- | --- |
| `1/16 - 2^-57` | `7/16` | `(2^53-1)/2^56` | `4459619162259456/9007199254740991` |
| `1/16` (retained) | `7/16` | `1/8` | `507/1024` |
| `1/16 + 2^-56` | `7/16+h` | `(2^52+1)/2^55` | `2229809581129730/4503599627370497` |

Both neighbour fractions are reduced with an odd denominator greater
than one. Adding the integer clock one leaves the same denominator.
The return must stop at time one after the first EN, before a second
native decision. The clock failure is independent of whether multiplying
a rounded duration by the rate would happen to recover the stored form.

**Can changing A's form rescue the exact time?** On the positive,
unclipped half-mixing chart with either adjacent pressure, any admitted
downward first EN leaves `y<b` and `y>=RN(3b/4)>1/4`. Here `RN`
denotes nearest-even rounding. The bound follows from monotonicity
of the two midpoints and the first held form of A being nonnegative.
Both `y` and `b` lie on the grid of spacing `h`. Their difference
is `N*h` with integer `0<N<2^51`, since `b-y<1/8`. The candidate
delay is consequently `4N/(2^53-1)` or `2N/(2^52+1)`. Neither odd
divisor can divide the smaller positive `N`. The obstruction therefore
holds for every such downward first EN at those two pressures. It makes
no claim about the density of admitted pressures elsewhere.

Reserve [two independent first windows](../../tests/operators/test_reception_return_pressure_neighbors.py)
on local Python 3.13.6. Compare the native RA/IL, both sides of the
compatibility crossing, the actual EN source and form, the post-IL
rate, the exact fractions, the stopping reason, final words, counts and
clock. Stop at the first discrepancy. The centre and historical triangle
are retained evidence and consume no new trajectories.

**Observed outcome.** Both reserved pressures produced the first RA on
A, IL on B and the crossing-driven EN on B at time one. The two first
references and the exact deficits and rates gave the predicted fractions.
The public return reported `unrepresentable_time` in both cases and
preserved the first EN. It opened zero recovery windows. Thus the
ordinary pressure is isolated along this coordinate with respect to
*contiguous* binary64 admission. The smooth real return and the broad
donor-form interval do not give a two-coordinate neighbourhood under
this exact-clock law. The two records are retained in
`artifacts/second-reception-pressure-neighbours-20261129/` with the
pre-execution overlay on Git base `f24cb5acfd9bc7013fc819adddbdecbebcba2e08`.
The overlay SHA-256 is `8b2e8a33f69c08bde6f34e55798c7c9bd2690a83e3b34a7eb5228369dce0337e`.

<a id="triangle-second-passage-clock"></a>
### Returning to a passage already established on the triangle

The [higher-pressure triangular case](#post-resonance-second-emission-passage)
contains an observed interval from 17/16 to 37/32 in which C goes from
below to above its floor. The second AL on A and C was supplied, with B
stationary on the full graph. One can locate the interior passage from
that episode without replaying it. Write `x`, `r` for C's represented
post-RA form and held rate recorded in the
[original case](../../tests/operators/test_post_resonance_emission_passage.py),
and `m` for binary64 0.2. The real time on that held row is
`T*=17/16+78396734325310/1170698040742801`.

The following are scalar predictions at four consecutive binary64
absolute times. Subtract 17/16 exactly from each time. Compare the
sign of `x+r*(T-17/16)-m` as a rational with the stored Euler expression
`RN(x+RN(r*(T-17/16)))`. The steps in the last column are relative to
`m`, with one step equal to `2^-55`.

| Absolute time in hexadecimal | Affine row relative to floor | Predicted stored form minus floor, in steps |
| --- | --- | ---: |
| `0x1.2124abbdacf26p+0` | Below | −1 |
| `0x1.2124abbdacf27p+0` | Below | 0 |
| `0x1.2124abbdacf28p+0` | Above | 0 |
| `0x1.2124abbdacf29p+0` | Above | +1 |

The middle two times bracket the unique crossing. The first stored
equality, first clock tick after the affine crossing, and first stored
strict excess occur at three different ticks. The positive slope and
monotonicity of the rounded one-step map give the ordering. These
values follow from the retained starting state and multiplication order;
the stored trajectory contains its original two samples. No operator
was dispatched at any of these four interior times. This gives the
triangle a concrete timing control for investigating which event can
actually initiate a further episode.

<a id="triangle-resonance-emission-renewal"></a>
## 34. Can the winning emitter's Resonance initiate a second joint Emission?

Use the three-member [matched preparations](#post-resonance-selector-reset).
The full triangle has unit edges. A and C own the two positive held
rows. B has zero pressure and is C's only phase-compatible neighbour
for Resonance (RA). This gives B a causal role even while its own form
is stationary. The earlier selector read returned RA on either side of
the floor. A new occurrence rule therefore requires a separate test.

**Prospective rule.** Supply the initial Emission (AL) on A and C at
time 1 and a single horizon of 3/16. Enable a one-use rule on this
call. After the first emitter reaches the signed floor, require an
actually completed RA on that emitter and read its live signed form.
If RA moved the emitter from the floor to strictly below it, offer the
original AL participants one further held AL for the remaining time.
Both must pass ordinary AL admission on the new state. A zero remaining
duration supplies no episode. The initial targets, occurrence rule and
horizon are inputs. The reset supplies the occasion. This rule does
not ask the selector for a new vote, and a crossing inside the second
episode does not itself dispatch an operator.

**Prediction before execution.** Write `m` for the represented floor
0.2. All three arms should reach the first floor on C at 17/16, with
A at `m−7/256` and C at `m`. C should execute RA there. With B at
1/8 its new form should be 0.18806337926810784. With B at 3/8 it
should be 0.2278521150410817. C's post-RA capacity should be
`k=1+1/(8π)` in both cases.

| B's form | Deliver the reset | Predicted second AL on A and C | Final clock |
| --- | --- | --- | --- |
| 1/8 | Yes | One admission over 1/8 | 19/16 |
| 3/8 | Yes | None, C finishes RA above the floor | 17/16 |
| 1/8 | Withheld | None, C finishes RA below the floor | 17/16 |

In the first arm A's held rate is 1/4. Its predicted floor passage
falls 7/64 after RA, at 75/64, and its endpoint is `m+1/256`.
C's held rate is `k/16`. Its predicted endpoint is the binary64 sum
of its reset form and `k/128`, still below the floor. Check B's
coordinates and operator word as well as all three unit edges.
Distinguish an admitted second AL from a new native visit
and an interior passage inferred from its two samples.

Reserve one independent preparation per row, plus three contract cases:
an invalid non-boolean switch before any flow, a reset exactly at the
initial horizon and a second AL rejected on its latent-form chart.
The latter must preserve the completed first AL and RA. Check the
[public call and its controls](../../tests/operators/test_triangle_reset_emission.py)
with a frozen working source and stop on the first discrepancy.

**Observed outcome.** The table's delivery column specifies whether
the rule was enabled. In the high-B arm there was no reset to deliver.
All three rows matched their predictions. Each
made one actual selector call on C and admitted B alone to the RA
proposal. Only the enabled low-B arm appended AL to the words of both
A and C. That arm ended with forms (0.20390625, 0.125,
0.1961867287663342) at 19/16. Its two-sample held row for A places
its interior floor passage at 75/64. C remained below the floor through
the renewal. The engine recorded no intervening selector visit. B kept
its form, capacity, pressure, phase and operator word in each arm, and
all three edge weights stayed one. All three contract controls passed,
including preservation of the post-RA graph after a rejected second AL.
The six results and the pre-execution source overlay are retained locally
in `artifacts/triangle-reset-emission-20261129/` on Git base
`f24cb5acfd9bc7013fc819adddbdecbebcba2e08`. The overlay SHA-256 is
`4f30b318909df5ce4df6a892e6560cf5d9aa05252da5ec3fa684892e3e27e7a0`.

This closes the occasion for one renewal under the supplied rule.
It also locates a remaining information requirement. At the two
post-RA stops (above-floor and withheld reset), A had the same four
primitive coordinates, clock, operator word, activation count and
two wait counts. Every deterministic decision rule using only those values gives the
same answer at both stops. The forms of A's neighbours do differ.
The current executor can read C immediately and carry forward A's
membership from the preceding AL. These observations leave open which
operator event could give A access to that difference at the right time.

<a id="triangle-reception-access"></a>
## 35. Can A receive the result of C's Resonance on the triangle?

At the [return of C's Resonance](#triangle-resonance-emission-renewal),
C reads B through U3 and the singleton stage writes C. It offers no
operator to A or B. The [pressure-arrival rule](../../src/tnfr/operators/dissonance_selection.py)
requires a Dissonance (OZ) contribution addressed to the receiver. C
chose RA. The retained records contain one selector call and no OZ
delivery. A can still be adjacent to C and receive its form at a
separately admitted Reception (EN). The original A has signed pressure
1/2, above the [strict EN ceiling](../../src/tnfr/operators/preconditions/reception.py)
of 0.15. Source availability and receiver admission are separate tests.

**Prospective comparison.** Keep the three unit edges, A,B,C ordering,
phases, capacities, initial forms, seed 43, raised grammar errors,
binary64 serial Euler and held pressures of section 34. Keep the
renewal switch off. Supply the first AL on A and C at time 1. Multiply
their initial pressures by a common factor `s` and divide the original
horizon 3/16 by `s`. Reserve `s=1` and `s=1/4`. The latter has
pressures (1/8,0,1/64) and horizon 3/4. Before RA the first floor
delay is `1/(16s)`. Scaling these dyadic rates and durations preserves
the represented AL increments on both active rows. At that hit C
reaches the floor `m` (binary64 0.2) and A reaches `a=m−7/256`.
C's pressure divided by the largest pressure magnitude remains 1/8.
Its capacity and phase inputs to the measured selector also agree.
Predict one RA on C using B alone and the same two post-RA forms
as in section 34. The two clocks are 17/16 and 5/4 respectively.

At this boundary, offer A one [strict EN](../../src/tnfr/operators/reception_selection.py)
in the designated arms. The opportunity and receiver are supplied.
The supplied source policy allows a phase gap up to π and relative
capacity gap up to 3/4. For A's capacity of 1/2 it admits incoming
capacities in [1/8,2]. Thus B (capacity 6) is excluded, while C is
eligible both at capacity 1 before RA and at `1+1/(8π)` afterwards.
All three edges stay in place. This EN filter has its own tolerances
and does not change the U3 filter used by C's RA.

Let `F(x) = (1−g)*a + g*x` with the engine's binary64 evaluation and
`g=1/(π+1)`, the prepared EN mixing coefficient. A successful EN
should read only C's current form `x`. Its local reference for a
sender exactly at the floor would be `F(m)=0.1792584806602991`.
Compare the following four independently prepared arms.

| Pressure factor | B's form | Offer EN to A after RA | Predicted A form and outcome |
| --- | --- | --- | --- |
| 1 | 1/8 | Yes | 0.17265625, strict pressure rejection preserves the post-RA graph |
| 1/4 | 1/8 | Yes | 0.17637634769110283, one EN reading C below the floor |
| 1/4 | 3/8 | Yes | 0.1859834575884237, one EN reading C above the floor |
| 1/4 | 1/8 | Withheld | 0.17265625, no EN despite the same reset and available source |

Both delivered values exceed A's previous form and lie below 0.2.
Their positions relative to `F(m)` distinguish the sender's two
outcomes given this receiver preparation. The sign of A's own increment
does not distinguish them. EN consumes a current donor form. The
experimenter knows that C has just performed RA at a verified floor
hit. An EN sample by itself carries no such operator history.

Reserve one first AL and one selected RA per arm, with three EN
offers in total. Compare the actual source, return clock, grammar
words, A's signed form, B and C's coordinates, edge weights and
commit boundary under refusal or withholding. The
[four-case test](../../tests/operators/test_triangle_reset_reception_access.py)
uses the existing public operators without adding a new occurrence
rule. Freeze the source before execution and stop at the first
discrepancy.

**Observed outcome.** All four reserved arms matched the table. At the
original pressure A's EN attempt raised the signed-pressure refusal and
preserved the entire post-RA graph. In each scaled delivery the EN stage
read one value from C, wrote the predicted form in A, and appended EN
to A's word at 5/4. In the withheld low-B control C reached exactly the
same post-RA form as in the delivered low-B arm. A stayed at 0.17265625
and its word ended in AL. Each arm retained one AL activation on A and
C, all three edges, and B's primitive state. The four responses and
the pre-execution source overlay are in
`artifacts/triangle-reception-access-20261129/` on Git base
`f24cb5acfd9bc7013fc819adddbdecbebcba2e08`. The overlay SHA-256 is
`8abfc9588c58482b755e3925dd97e61f0be8762758bb67e2b3ac4eea4cdffa71`.

**Why the reception opportunity is still open.** A's compatibility policy
already selected C as an EN source before the first AL in every arm. The held AL kept
their capacities and phases fixed. At RA, C's capacity moved farther
from A's and its phase stayed fixed. More generally, for any fixed
pair of these phase and capacity tolerances, a C eligible to A after
this RA was already eligible before it. The phase gap is unchanged and
the relative capacity gap grows from 1/2 to `1−(1/2)/(1+1/(8π))`.
Thus entry into this source set cannot time A's EN here. The completed
EN gives A a local form that distinguishes the two donor outcomes on
this preparation. A rule for deciding from that value, and an occasion
for receiving it, are separate requirements.

There is a concrete way to test delivery without naming A a second time.
With the selected tolerances, only A among C's neighbours accepts C as
an EN source after RA. B requires a source capacity of at least 3/2,
which exceeds C's returned capacity. This direction of the EN relation
can identify a recipient on the unchanged triangle. It leaves open
whether a fresh reset at C could supply the single occasion for EN.

<a id="triangle-addressed-reception"></a>
## 36. Can the reset itself address one Reception on the triangle?

Use the receptive [three-member preparation](#triangle-reception-access).
Supply one initial Emission (AL) on A and C, time 1, a 3/4 horizon,
the same held pressures (1/8,0,1/64) and the same EN policy (π,3/4).
Keep seed 43, binary64 serial Euler, strict grammar and the three unit
edges. Introduce one occurrence rule. On a verified first floor hit
immediately followed by a committed Resonance (RA) below the floor,
inspect which outgoing neighbours accept that winner as an incoming
source for Reception (EN). Exactly one neighbour must accept it, and
the winner must be that neighbour's only selected source. On that
condition, offer the existing strict EN there at the current clock.
The source's live transition supplies the occasion. The caller supplies
the rule and its tolerances. The rule supplies neither a waiting
schedule nor a separate vote by the receiver.

**Predictions fixed before execution.** C should win at 5/4 and read
B alone for RA in each scientific arm. For B at 1/8, C should return
to 0.18806337926810784. Under the new rule A should immediately record
EN, consume only C's form and reach 0.17637634769110283. B's capacity
excludes C as a source. With the same reset and delivery disabled, A
should retain 0.17265625. For B at 3/8, C should return above the floor
to 0.2278521150410817 and leave A at 0.17265625 even with the rule
enabled. Each arm should have a single selector call, on C. Stop at the
response. Reading the record again cannot supply a fresh occurrence.

Reserve [these three arms and three contract controls](../../tests/operators/test_triangle_addressed_reception.py).
At original pressure predict strict EN refusal and preservation of the
whole post-RA graph. Selecting both alternative reset rules should
reject before AL. With capacity tolerance 7/8, A and B should each
accept C alone, so the address is ambiguous and no EN should occur.
The six preparations budget five first AL episodes, five RAs, one
completed EN and one refused EN. Freeze the source before execution
and stop on the first discrepancy.

**Observed outcome.** All six cases passed. On the enabled low-B
branch the unique recipient was A. Its strict EN immediately read
0.18806337926810784 from C and changed A's form from 0.17265625 to
0.17637634769110283 at 5/4. C was the sole selector caller. The
above-floor and withheld branches produced no receiver word. Broadening
the tolerance to 7/8 introduced a second compatible recipient and
delivery abstained. A refused EN at its original pressure without
undoing C's RA. This demonstrates a finite directed response with an
address and timing determined by the live state under the declared
rule. The [public executor](../../src/tnfr/operators/dissonance_selection.py)
ends at the response. The results and prospective overlay are retained in
`artifacts/triangle-addressed-reception-20261129/` on Git base
`f24cb5acfd9bc7013fc819adddbdecbebcba2e08`, overlay SHA-256
`84fcb1d58c42bcbe9a1e920ea30be9ba87ad8aae9080f8780ca86014456b1483`.

<a id="triangle-organization-feedback"></a>
## 37. Does the receiver's next action close the triangle's feedback?

**Question and intervention.** For this prepared triangle, ask whether
its response can regenerate another occasion for coordinated activity.
The one-use rule in [section 36](#triangle-addressed-reception) ends at
EN. That API boundary alone cannot settle the organizational question.
Grant a further joint AL on A and C to both the addressed low-B history
and its withheld control. Compare the first ensuing action, the physical
time it takes, and any signal returning to a peer. This is an externally
granted continuation, deliberately favourable to feedback; it does not
test how the second AL arises. A recurrent response would be evidence
towards maintenance. Acquisition from unprepared states and recovery
after a disturbance have separate criteria.

**Predictions before execution.** Start both histories independently as
in section 36, ending the first call at 5/4. Preserve its full graph and
restrict the second episode to the remaining 1/2 of the original horizon.
B is at 1/8; C has reset to `c=0.18806337926810784`. The held rates
on A and C are `1/16` and `k/64`, with `k=1+1/(8π)` as represented.
For A's measured form `a`, compare the two exact positive delays
`16(m−a)` and `64(m−c)/k`. C would require approximately 0.73471
in either history. A wins inside the time budget in both.

| Earlier EN on A | Predicted delay of A | Predicted clock of A's hit | Represented C form at the hit |
| --- | ---: | ---: | ---: |
| Addressed | 212782943470959 / 562949953421312 | ≈ 1.627978436942355 | 0.19420428116025998 |
| Withheld | 7/16 | 27/16 | 0.19517131007905592 |

Use the existing [single-source crossing entry](../../src/tnfr/operators/dissonance_selection.py)
with A as the predicted first hitter. This choice is justified by the
independent comparison of both rows. At these delays the exact affine
C endpoint need not be representable. Require both its ideal value and
its actual Euler endpoint to be strictly below the floor. Check its
measured endpoint against the binary64 product followed by addition.
Require A to hit the represented floor exactly at its exact clock.

Predict that the default selector chooses Dissonance (OZ) on A in both
histories. The measured Sense Index uses the same phases and capacities
and A has normalized pressure one. Strict OZ is admitted at the floor.
The noise-free gain `(π+1)/π` gives a new local pressure
0.16478873577297384 and leaves A's form at the floor. Both incident
phase gaps are 2π/3 and exceed the propagation radius π/2. Predict an
empty contribution set, no receiver choice, and failure of the strict
below-floor entry condition on A if the same episode is requested
again. The original clock budget has time left.

Reserve [two histories](../../tests/operators/test_triangle_reception_feedback.py)
with the same support, seed, strict grammar, held pressure and serial
binary64 path as section 36. Budget two first AL/RA paths, one EN,
two externally granted AL episodes and two source decisions. Stop
after OZ and check rejection at the next entry without another flow.
Freeze before running and stop on a discrepancy.

**Observed response and organizational verdict.** Both histories
matched their predicted first hit and C endpoint. Reception advanced
A's next action by exactly 33507661150865/562949953421312 time units
(about 0.05952). In both cases A executed OZ, retained form 0.2
and acquired one unit of U2 debt. The stage produced zero outgoing
contributions. B and C had no receiver decision, and the attempt to
restart the same crossing law was rejected before any write with time
still available. The two JUnit records and the pre-execution overlay
are retained in `artifacts/triangle-reception-feedback-20261129/` on
base `f24cb5acfd9bc7013fc819adddbdecbebcba2e08`, overlay SHA-256
`137b0ca06969636885967823a2e815cb1618358946579a1ba22ad4f36d892fce`.

The prepared triangle supports conditional, directed coordination
from B through C to A and a receiver response that affects the time of
a subsequent action. These transitions do not sustain a cycle under the
tested law, even with the extra joint AL. The original participants,
topology and occurrence rule were supplied. Acquisition of this organization
and recovery of a collective identity were not tested.

**Which changes could reopen the investigation?** Two bounds
distinguish this stop from exhausting the clock budget.

1. After the first low-B reset, merely granting further ENs between A
   and C cannot regenerate the floor crossing. For `U=25/128` both
   forms are below `U<m`. The actual binary64 [EN kernel](../../src/tnfr/operators/_neighbor_epi_kernel.py)
   is monotone in both inputs at this fixed positive mixing coefficient
   and gives `F(U,U)=U`, where here `F(a,c)=(1−g)*a+g*c`: the
   [corner argument](#rounded-reception-corner) applied to an upper bound.
   Induction preserves that upper bound for any order of these
   receptions without intervening form growth. This bound starts
   before the granted second AL.
2. Aligning phases alone would still leave the first OZ too weak.
   For any positive EN-admitted pressure on the multiplicative
   [noise-free OZ branch](../../src/tnfr/operators/__init__.py),
   `1e−9 < p < 0.15`. Write `G` for the represented gain
   `(π+1)/π`. The jump `abs(RN(G*p)−p)` is at most
   `0.15*(G−1)+2^-55 < 0.04775`: the product is below 0.2,
   and subtraction of these two positive binary64 values is exact
   since their ratio is between one and two. Unit conductance and
   the [phase and frequency weights](../../src/tnfr/dynamics/propagation.py)
   can only reduce this amount. The minimum delivered increment is
   0.05. At `0 ≤ p ≤ 1e−9` OZ sets pressure to 0.1 instead.
   In this specific triangle A's frequency ratios to C and B are
   at most `0.5/k` and `1/12`; even a 0.1 jump delivers less
   than 0.05. The bound concerns the first OZ with pressure held
   since EN, this gain, unit edges and these propagation rules.

Further duration or a repeated reading of the same forms cannot
restore the missing return. A different operator-grounded source of
positive-time activity and reciprocal influence would be a change of
mechanism. The repository separately establishes [conditional
acquisition from supplied constituents](RELATION_FOUNDATIONS.md#passive-contact-acquired-response)
under its passive contact laws and [recovery of a prepared winding
organization](NATIVE_FOUNDATIONAL_ACCOUNT.md#native-foundation-scope-decision)
under a different law. Each conclusion retains its own preparation.

<a id="triangle-post-oz-read-and-clock"></a>
## 38. What could C read after A's Dissonance, and when?

**Source and question.** Section 37 stopped with A at its form floor `m`,
B at 1/8 and C still below `m`. On the addressed branch the returned C
form is 0.19420428116025998. The capacities in A,B,C order are
`(1/2,6,k)`, with represented `k=1+1/(8π)`; the phases are
`(2π/3,0,0)`. All three edges are reciprocal with unit weight and
distance. The pressure on A changed from 1/8 to `G/8`, for represented
`G=(π+1)/π`. The other two pressures stayed at 0 and 1/64. Let `u` be
that single pressure increment. The OZ stage committed an empty set of
deliveries and left one U2 obligation on A.

**Same clock.** Both preceding second Emissions start at time 5/4 with
the same C form `c` and held rate `r=k/64`. Throughout their overlapping
interval C follows `c+r s` at elapsed time `s`. Its two recorded endpoint
forms are sampled at different stopping times. Their difference is explained
by `r` times the stopping-time difference. Subtracting that product from
the actual difference (withheld EN minus addressed EN) leaves
`−2.98×10⁻¹⁸` in form units, within endpoint rounding.
The earlier Reception on A carries information into that stopping time.
Testing a later influence on C requires copies of one cut compared at the
same clock. No recorded C action intervenes after A's OZ.

**What counts as a next occasion?** The [Emission episode](../../src/tnfr/operators/emission_episode.py)
has consumed its interval. The [arrival decision](../../src/tnfr/operators/dissonance_selection.py)
consults a receiver only on a fresh, addressed contribution from this
stage. Withholding that empty delivery set gives the same empty set of
receiver actions. The local pressure write, propagation log and grammar
obligation schedule no positive-time event in this law. The reset-triggered
EN option belongs to the winning RA that created its reset and was already
consumed. A new native batch, timer or pressure refresh supplies a different
opportunity or law. Absence of a next action leaves its event time undefined.

Even if C alone were observed for a later crossing of the old floor, its
remaining ideal waits from the two represented endpoints would be respectively
`417625555311958/D` and `347943778058424/D`, with `D=1170698040742801`.
They follow directly from `(m−x_C)/r` and exceed the respective time left
before 7/4 (about 0.12202 and exactly 1/16). Both reduced denominators
are odd and exceed one. The existing floor-event API also requires an
exact binary64 duration, so increasing its horizon alone cannot realize
these particular crossings. This representation condition is separate
from existence of the crossing in the ideal affine law.

In a proposed continuation holding pressure, capacity, phase, support,
edge weights and metric fixed, all four tetrad channels and the freshly recomputed Sense Index are
constant between events, even if forms move. A time-independent, memoryless
guard using only these readings is already true at the cut or stays false.
It cannot determine a **first strictly positive waiting time**. Keeping a
timer, a temporal integral or a moving form coordinate changes that premise.
The fuel for a read is nevertheless present. On the unit triangle,
`Φ_s(i)=Σ_{j≠i} p_j`, so A's write gives the vector `(0,u,u)`.
Even the exact reconstruction `p_i=(Σ_j Φ_s(j))/2−Φ_s(i)` from the three
simultaneous fields supplies neither an address nor a clock.

**Prospective controls on a projection of the retained cut.** Use the
represented primitive readings of the addressed branch. Keep the history
and strict local admission needed for the Reception control explicit.
The preparations are constructed inputs to the named readers and reset.
They do not resume the retained graph. Budget four calls to a supplied
Reception on the addressed branch and six static selector snapshots
(two recorded forms, three source pressures). Use serial
binary64, no refresh, no propagation, no predecessor episode, no parameter
search. Retain the source before evaluation and stop on a discrepancy.

1. Repeat the static observation at each of the two recorded C form values,
   keeping that value fixed across its comparison. Compare a copy carrying
   `p_A=G/8` with one withholding only its increment (`p_A=1/8`).
   Recompute the Sense Index and ask what the
   default selector would propose, without offering a visit. C sees the
   population maximum in `ρ_C=p_C/max|p|`. Its score is
   `αk/6+(2/3)β+γ(1−ρ_C)`. The score increases while staying between
   0.25 and 0.5, and `ρ_C` decreases from 1/8 to `1/(8G)`. Both ratios
   lie below the default cutoff 0.133, so C's proposal stays RA and B's
   stays IL. As a control of the reader, set only `p_A=G/16` at the same
   phases. C now crosses the pressure cutoff and should propose NAV.
   This third setting is a counterfactual input, not a completed handler.
   [Static observation controls](../../tests/operators/test_triangle_post_oz_observations.py)
2. In the two copies of the same addressed cut, supply a read by C at
   elapsed time `s=0` or `s=1/32`. Both times lie inside the remaining
   original budget. Materialize the held, unforced, unclipped affine form
   coordinates at that time. The existing EN policy `(π,3/4)` admits only
   A as C's donor: the relative capacity gaps to A and B are respectively
   `1−(1/2)/k < 3/4` and `1−k/6 > 3/4`. A strict offered EN mixes this
   donor's form with C's. With `g=1/(π+1)`, the ideal between-copy
   difference in C immediately after that EN is

   ```text
   Δx_C(after EN) = g ν_A u s = g (G−1)s/16 .
   ```

   Predict zero at immediate Reception and approximately 0.000150111 at
   1/32. Check the actual donor, observed form and represented reset in
   both copies. Before the supplied read C's form agrees across copies.
   The test assigns the same occasion in both arms. Its result measures
   the information a receiver can use if an occasion exists.
   [Strict Reception comparison](../../tests/operators/test_triangle_post_oz_form_read.py)

**Observed response.** The four parametrized cases passed in one evaluation
of the frozen protocol. In the six static snapshots, retaining A's pressure
write raised the potential at B and C by exactly the represented increment
`u`. C's Sense Index increased at both recorded forms. The default selector
still proposed RA for C and IL for B. Lowering A's pressure to `G/16`
instead gave NAV at C, as predicted. None of these queries dispatched an
operator.

Each of the four supplied EN stages admitted C under strict grammar, read
A as its sole compatible source, and appended EN to C's history. The forms
below are C's EPI immediately after the read. C had identical EPI in the
two arms immediately before each matched read.

| Elapsed model time from A's OZ | A's pressure write suppressed | A's pressure write retained | Retained minus suppressed |
| --- | ---: | ---: | ---: |
| 0 | 0.19560367490187203 | 0.19560367490187203 | 0 |
| 1/32 | 0.19646038420211193 | 0.1966104952942576 | 0.00015011109214566054 |

The positive-time prediction was 0.00015011109214563837. A's OZ
changed its held rate. Elapsed time then separated A's two forms, and
C's EN mixed a fraction of that difference into C. At zero elapsed time
both EN stages changed C by the same amount. This isolates a conditional
return to the original donor in the projected states. The closed episode
in section 37 supplied no such read.

Before the read, C has the same local operator history and the same own
form, pressure, capacity and phase histories in the two projections.
A deterministic decision based solely on those inputs would give the same
occasion in both arms. Such an occasion could still let C sample A. To
attribute the *occasion itself* to A's write, its cause would have to read
a differing input, for example an edge observation, before making that
decision. The signs also matter for [full recovery after EN](#peer-recovery-opportunity):
both offered ENs raise C's form, and its held rate is positive. Continuing
that rate cannot return C to its lower pre-EN form.

The pre-execution source and JUnit are retained locally in
`artifacts/triangle-post-oz-read-20261129/` on Git base
`f24cb5acfd9bc7013fc819adddbdecbebcba2e08`. The overlay SHA-256 is
`c12a490a244f15f20d87ba1016774868b933b319fc0d8898280c99244ea56140`.

<a id="direct-reception-at-recovery"></a>
## 39. Can B read A when B recovers the form it had before Reception?

In the [closed pair](#peer-recovery-opportunity), the first Reception (EN)
on B records both its old EPI `b` and its new EPI `y<b`. The full-recovery
policy retains that reading within the call. With positive constant
Emission (AL) rate `r_B`, the unique first return to `b` is after
`(b−y)/r_B`. The reference comes from B's action. Choosing full recovery
as the event is a constitutive premise. The recorded action and its level
do not themselves specify which operator should execute on return.

The existing policy opens a joint native batch there. Its optional
[changed-Resonance rule](#changed-form-on-compatible-edge) reads A only
after A has actually executed Resonance (RA). Test a distinct premise
at the earlier cut: once the same genuine EN and the ensuing joint AL
have produced B's full recovery, offer one strict EN to that receiver
on its still-compatible incoming edge. Stop there. The comparison arm
stops at the very same recovery and withholds only this last EN. Neither
arm asks for a second native decision. The caller supplies the first
unit window and the constitutive policy. The first EN identifies B and
its donor, and the held dynamics determines the second clock.

**Prediction fixed before evaluation.** Use two independently prepared
copies of the [earlier pair](../../tests/operators/test_reception_return_timing.py)
with A then B, a single unit edge, aligned phases, seed 83, initial forms
`(3/16,3/16)`, capacities `(5/8,4)`, pressures `(1/256,1/16)`,
the preparatory Coherence (IL) words, strict grammar, and EN mixing 1/2.
Keep the same compatibility bounds `(0,11/16)`, measured Sense Index,
held pressures, zero forcing and serial binary64 Euler. The only change
between arms is the action at the authenticated return.

At time one predict the same native RA on A, IL on B and first EN from
A to B in both arms. EN reads A at `1285/4096` and lowers B from
`b=7/16` to `y=3077/8192`. The held rates `(5/1024,1/8)` give a delay
of `507/1024`. At time `1531/1024`, the exact dyadic forms in the order
A,B should be `(331495/1048576,7/16)`. The joint AL appends one AL to
both words. B's word is then `IL AL IL EN AL`, its pressure is 1/32,
and the live capacity gap to its only neighbour is 11/16, admitted at
equality. These facts permit a strict EN on B and specify its source.

| At the recovered cut | B's final EPI | A's final EPI | Additional event |
| --- | ---: | ---: | --- |
| Observe | 7/16 | 331495/1048576 | None |
| Receive | 790247/2097152 | 331495/1048576 | One EN on B from A |

The predicted signed difference on B is `−127257/2097152`. The clock,
A's history and both native waiting counts should agree across arms.
Check the actual first EN observation, return episode, two histories,
selected source, last form read and lack of a second native batch.
A final scalar alone could confuse this action with the ordinary later
RA on A, which in this preparation happens to give A the same value.
The [triangle sign control](#triangle-post-oz-read-and-clock) uses prior
evidence: there EN raised C, and positive held growth takes it farther
from its own pre-EN form.

Reserve two calls of the public return entry, two first windows, two
recovery AL episodes and at most one direct EN. Freeze the working source
and [comparison](../../tests/operators/test_direct_recovery_reception.py)
before evaluation. Stop on a discrepancy. No triangle trajectories, further
returns or parameter searches enter this comparison.

**Observed response.** Both arms reproduced the predicted first EN and
reached the same pair of forms at the same clock. With the final read
withheld, B ended at 7/16. With the rule enabled, B read A at exactly
331495/1048576 and ended at 790247/2097152. Its signed response was
exactly −127257/2097152. A kept the same form and word in both arms.
Only the receiving arm appended EN to B's word, and both members kept
one native visit. B's earlier EN supplied the reference and identified
the receiver. Recovery timed this second action under the declared rule.
A's form determined how much B changed. No later visit, address, delay
or donor RA was supplied. The reference lived in the return call.
Persistence of that memory across calls would require its own mechanism.

The one matched comparison passed in the predeclared two calls. The
sources and JUnit are retained in `artifacts/direct-recovery-reception-20261129/`
on Git base `f24cb5acfd9bc7013fc819adddbdecbebcba2e08`.
The pre-execution overlay SHA-256 is
`22b4d6dda82257c3927d5854b54b7c516e66a04e7428f2454c636a8670ff1a01`.

**What would repetition imply?** Consider an ideal extension that rearms
after each EN at the same reference `b`, with identical rates, unchanged
edge eligibility and each required AL and EN admitted. At a read let
`d=b−a>0` be the difference between B's recovered form and A's current
form. Reception with mixing fraction `g` lowers B by `g d`. Its next
recovery then takes `g d/r_B`, during which A advances by
`r_A g d/r_B`. The new difference is therefore

```text
d_next = (1 − g r_A/r_B) d .
```

For the rates above and `g=1/2`, the factor is `251/256`. The ideal
waits would shorten geometrically. Starting from the first EN at time
one with `d=507/4096`, their sum is `d/r_A=507/20`: the forms would
meet in the limit at structural time `527/20`. The successive contrasts
would approach zero. This is a bound on the hypothesized real-arithmetic
repetition. The executed rule consumes one return. A binary64 execution
would also have to admit every individual duration, endpoint and grammar
step. A stationary A would change the recurrence, but the
[joint AL owner](../../src/tnfr/operators/emission_episode.py) requires a
positive held rate for each target. Setting A's rate to zero while
retaining the same two AL targets is outside that law.

The [comparison at the next recovery](../EMISSION_EPISODES.md#equal-recovery-clock)
checks this direct read against the native RA/IL relay at the same B form
and clock. It derives a finite continuation bound for the relayed pair.
