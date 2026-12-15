# Pulse foundations: events, the nodal balance and what is read from them

<a id="pulse-status"></a>
**Status.** This chapter is the base of the canon since 2026-12-09, when
the owner decided its [refoundation](https://github.com/fermga/TNFR-Python-Engine/blob/482ac4ed1474316585e86f050dc87189a49d40df/theory/CANON_REFOUNDATION.md).
It states what
is primary, the law, the nodal balance and what is read from them. The law
is the [floor rule set as it stands](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-set-as-it-stands),
and the chapters of that line keep its rules, its proofs and its readings.

Each statement below is a definition, a rule of the law, a premise, a
proved statement or an open point, and says which. The law is a selected
one: nothing here shows that no other law fits these definitions, and
nothing is compared with data. The theorems of the earlier formalization
hold for their models, and [section 10](#pulse-earlier-formalization) says
what each of its terms is here.

<a id="pulse-units"></a>
## 1. What is primary

The primary fact is an event of a unit. Between two events the forms of a
medium flow, and at an event one unit reorganizes. Frequency, phase,
pressure, time and coherence are read from that, and none of them is a
coordinate that a rule of its own moves.

**Definitions.**

- A *unit* holds a form `x`, an inverse rate `h > 0` and the memory of its
  own events. A conductance `c > 0` joins it to a *sink*, a held form `s`.
  Its *rate* is `r = 1/h`.
- A *medium* is a set of units with the *pairs* of them that can relate. A
  pair holds a *full conductance* `kappa_ij > 0` and a *relation*
  `k_ij = k_ji`, its present conductance, from zero to the full one. A pair
  at zero is no relation.
- An *event* is an *emission* of a unit: its form rises by the *boost*
  `X > 0`. An *instant* holds the emissions that happen at one time, each
  unit once: every unit that comes to stand at its level at that time,
  and has not emitted in the instant, emits in it. A unit that still
  stands at its level after its rise emits again at that time, in
  another instant.
- The *memory* of a unit is the time `l` of its last emission and a
  *period* `P`.

In the engine a unit is a node of positive capacity joined to a held node
of zero capacity, and a relation is an edge with its conductance as
weight ([terms of the line](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-terms)).

<a id="pulse-law"></a>
## 2. The law

The rules of the set, each with its chapter and its status, are in
[the set as it stands](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-set-as-it-stands),
which owns their wording. This section states the two that the nodal
balance reads and names the others.

**Flow (rule).** Between two instants every form follows

$$h_i\,\frac{dx_i}{dt}=c_i\,(s-x_i)+\sum_j k_{ij}\,(x_j-x_i).$$

Write `Q_i = c_i (x_i - s) + sum_j k_ij (x_i - x_j)` for the *outflow* of a
unit. The flow is `h_i dx_i/dt = -Q_i`.

**Emission (rule).** A unit emits when its outflow falls to
`c_i (f - s)`, the outflow that a unit alone has at its *floor* `f`. Its
form then rises by `X`. The rule reads the unit and its relations and
nothing else.

**Sink ratio (premise, adopted).** `rho = X / (f + X - s)` is the one
number without dimension of a unit alone. The set takes `rho = 1 - 1/e`,
by [Proposition 31](FLOOR_PRESSURE.md#floor-rule-level) and the owner's
decision of 2026-12-04.

**The other rules.** A unit keeps the time of its last emission and a
period, and a *gate* of a quarter turn says when it takes a new period. At
an instant every pair with a unit that emitted is *written*: its relation
moves by a share toward its full conductance times the resonance of its
two units, read on their stages and their periods. When an instant has
closed, every pair with one emitter *exchanges* one step of rate: a
premise that no step derives. The units that share every emission are a
*part*, and the *remesh* replaces a medium by the medium of its parts.

**The same flow in the chart of the engine.** Let `d_i = c_i + sum_j k_ij`
be the total conductance of a unit, `nu_i = d_i / h_i` and
`p_i = -Q_i / d_i`. Then `p_i` is the mean form of the neighbors of the
unit, its sink included and each counted by its conductance, minus its own
form, and

$$\frac{dx_i}{dt}=\nu_i\,p_i .$$

That is the nodal row of the earlier formalization with the form term of
its pressure alone. The law keeps the row as its flow between events. The
engine stores `nu_i` as the capacity of the node and `p_i` as its pressure,
and the emission is a floor on that pressure: the unit emits when
`-p_i d_i` falls to `c_i (f - s)`.

<a id="pulse-form-bounds"></a>
**Proposition P2 (the forms of a medium are bounded).** Let every form of
the start lie above the sink and every relation at or below its full
conductance, and write `K_i` for the sum of the full conductances of the
pairs of a unit.

1. Let no form of the start lie above `U`, with
   `U >= f + X (1 + K_i / c_i)` for every unit. Then no form of the run
   lies above `U`.
2. While the forms flow, between the instants of two times, no form lies
   below the floor.

*Proof.* A unit emits when its outflow stands at its level or under it:
`c (x - s) + sum_j k_j (x - x_j) <= c (f - s)`, so at or below the mean of
its floor and of the forms of its relations, each counted by its
conductance. (1) Every form lies above the sink, at the start by the
premise and later by the second statement. So between two instants the
highest form of a medium falls, since its unit sends form to its sink and
to no higher unit. With the forms of its relations at or below `U` and
`k = sum_j k_j <= K`, a unit emits at or below `(c f + k U) / (c + k)`,
and its rise leaves it at or below `U` exactly when
`U >= f + X (1 + k / c)`. (2) A unit of lowest form has no lower relation,
so its outflow is at most `c (x - s)`. Below the floor that is under its
level, so it emits at once, and again in further instants of the same time
while it stays the lowest unit and below the floor. Each emission raises a
form by `X` and no form passes `U`, so the instants of one time are
finitely many, and they end with every form at the floor or above. In the
flow a form that reaches the floor as the lowest of its medium stands at
its level or under it, so it has emitted before it falls below.

The law therefore has no level of form of its own, and a chart can declare
the bounds that the law keeps. The
[canonical package](../src/tnfr/pulse/law.py) runs the set in the chart in
which the sink stands at zero, the boost is the unit of form and the sink
conductance the unit of conductance. It declares the sink as the lower
bound of form of the engine and one boost above `U` as the upper one, so
that no stage of an operator cuts a form.

<a id="pulse-kernel"></a>
**Proposition P6 (the flow in closed form).** Let `y_i = x_i - s`. Let `L`
be the symmetric matrix with `L_ii = c_i + sum_j k_ij` and `L_ij = -k_ij`,
so that the outflows are `Q = L y`, and `R` the diagonal matrix of the
rates `r_i = 1 / h_i`. Call *margin* of a unit its outflow above its level,
`m_i = Q_i - c_i (f - s)`. Between two instants:

1. `y(t) = R^(1/2) U exp(-M t) U^T R^(-1/2) y(0)`, where `U M U^T` is the
   spectral form of the symmetric matrix `R^(1/2) L R^(1/2)`, whose
   eigenvalues `mu_k` are positive. Every margin is then a sum of decaying
   exponentials, `m_i(t) = sum_k A_ik e^(-mu_k t) - c_i (f - s)`.
2. While every margin is positive every form falls.
3. At a time at which every margin is positive, let `v_i` be the slope of
   the margin of a unit and `b_i = sum_k |A_ik| mu_k^2 e^(-mu_k t)`. Then
   no margin reaches zero in the time
   `min_i 2 m_i / (sqrt(v_i^2 + 2 b_i m_i) - v_i)` that follows.

*Proof.* (1) `dy/dt = -R L y`, and `R L` is similar to
`R^(1/2) L R^(1/2)`. `L` is the sum of the diagonal of the sink
conductances, which are positive, and of the Laplacian of the relations,
so both are positive. (2) `h_i dx_i/dt = -Q_i = -(m_i + c_i (f - s))`,
with the floor above the sink. (3) Every term of the second derivative of
a margin has the absolute value `|A_ik| mu_k^2 e^(-mu_k t)`, which falls
in time. So that derivative stays within `b_i` from that time on, and
`m_i(t + tau) >= m_i + v_i tau - b_i tau^2 / 2`, whose right side is
positive up to its positive root.

So the law needs no step of a flow. The
[kernel](../src/tnfr/pulse/kernel.py) of the engine evaluates the first
statement and looks for the first unit at its level by advancing the time
of the third: a Newton step taken from the safe side, which reaches the
first crossing in a handful of evaluations and cannot step over one. It
then applies the rules of the set at the instant, and executes no
registered stage. It is a second execution of the one law, beside the
[staged one](../src/tnfr/pulse/law.py), which executes the emissions and
the exchange through registered stages under the live grammar, keeps the
memory, the gate and the write as rules, and integrates the flow at a
declared step, in about half a second for an event. The two write
[one record](../src/tnfr/pulse/record.py) of what occurred at every
instant, leave one state on the graph, and either continues a run of
the other. The arithmetic of the kernel is binary64, and its rounding
carries no certificate. It holds its times on the clock of the graph, so
an instant is told within the spacing of that clock, and it refuses a
clock that does not tell the stretch flowed to a crossing.

<a id="pulse-nodal-balance"></a>
## 3. The nodal balance

**Proposition P1 (nodal balance).** In a run of the law let a unit emit
`N` times in the stretch from `t_0` to `t_1`. Then

$$x_i(t_1)-x_i(t_0)=N\,X-\int_{t_0}^{t_1}\frac{Q_i}{h_i}\,dt .$$

*Proof.* Between two instants the form follows the flow. At an instant the
form of a unit changes at its own emission, by `X`, and at no other
occurrence: the write changes relations, the exchange inverse rates and
the memory no form. Add the changes over the stretch.

The identity is an accounting, and its content lies in what each term is.
Write `nu_f = N / (t_1 - t_0)` for the rate of the events of the unit over
the stretch.

**Corollary 1 (a unit that keeps a rhythm).** Over a stretch that returns
the unit to its form,

$$\nu_f\,X=\Bigl\langle\frac{Q_i}{h_i}\Bigr\rangle ,$$

with the mean taken over the stretch: the events of the unit per unit time,
times the change of one event, equal the mean rate at which form leaves
the unit. A [settled](FLOOR_TIME.md#floor-rule-time) medium repeats its
cycle, so every unit returns to its form over it.

**Corollary 2 (a unit alone).** A unit alone emits
`(c/h) / ln(1/(1 - rho))` times per unit time, which is `c/h` at the
adopted sink ratio: its capacity in the chart of the engine
([Proposition 31](FLOOR_PRESSURE.md#floor-rule-level)).

<a id="pulse-nodal-equation"></a>
**The nodal equation (definition).** The nodal equation of the canon is
this balance. The *structural frequency* `nu_f` of a unit is the rate of
its events, and the *reorganization of an event* is its boost. Structural
change is the rate of events times the change of one event, plus what
flows between events. Counted in its own events, which are its own time, a
unit changes by one boost per count and by the flow in between.

**The two readings of the founding equation.** The founding document
writes `dEPI/dt = nu_f DeltaNFR`, defines `nu_f` as coherent events per
unit time and `DeltaNFR` as the change of the node between two consecutive
states, and says that the derivative is a rate of reorganization in a
time that is not that of the external clock
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-complete-reading-of-the-founding-document)).
It gives both factors the unit of a rate and records the mismatch. The
earlier formalization reads the equation as the flow row alone: `nu_f` is
the capacity `nu_i` and `DeltaNFR` the pressure `p_i`, a difference of
forms. The balance reads it on the events: `nu_f` is a count per unit time
and `DeltaNFR` a change of form per event. Both readings balance in their
units. They give `nu_f` one value on a unit alone, by the premise of the
sink ratio, and they part on a unit with relations, whose capacity counts
its relations and whose rate of events is the rhythm that it holds. The
canon keeps both with their names: the row is the flow between events,
and the frequency is read on the events.

The row alone has no rhythm. Write it `x' = -H^-1 B x` about its rest,
with `H` the diagonal of the inverse rates and `B` the symmetric matrix of
the conductances, whose entries off the diagonal are not positive. Then
`exp(-H^-1 B t)` has no negative entry: the response of a form to a push
on any form never changes sign in time, so no frequency of a periodic push
is answered more than a constant one. Rhythm, synchrony and resonance come
from the events.

<a id="pulse-read"></a>
## 4. What is read, not stored

| Quantity | How it is read | Owner |
| --- | --- | --- |
| Structural frequency | The rate of the events of a unit over a stretch. The frequency that it holds is `1/P`, and the one that it has alone is `c/h` at the adopted ratio. | [Memory](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-stage), [level](FLOOR_PRESSURE.md#floor-rule-level) |
| Phase | The *stage* of a unit: the time since its last emission over its period, as a share of a turn. No rule moves a phase. The stored phase of the engine is written from the stage before each stage of an operator that reads it. | [Memory](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-stage) |
| Capacity | `nu = d/h`, the chart of the flow. It is computed again whenever a relation or an inverse rate changes. | [The set](FLOOR_EMISSION_ORGANIZATION.md#threshold-rule-decision) |
| Pressure | `p = -Q/d`, computed from the forms. A write on stored pressure leaves nothing in a law that computes it. | [Floor on pressure](FLOOR_PRESSURE.md#floor-rule-pressure-floor) |
| Time | The count of the emissions of a unit. Two units compare their counts through their lag. | [Times](FLOOR_TIME.md#floor-rule-time) |
| Rhythm of a medium | The rhythm that its units share at rest. | [Rates](FLOOR_RATES.md#floor-rule-rates) |
| Organization | The pairs that resonate at every reading of a window, and their connected parts. | [Criterion](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-criterion) |
| Coherence | The share of its full relations that a medium holds: on the whole, on the pairs of one unit, inside a part and between parts. | [Section 5](#pulse-coherence) |

The inverse rate `h` is the state behind the capacity. A unit alone at the
adopted ratio has the period `h/c`, so with the sink conductance as the
unit of conductance the inverse rate of a unit is the period that it has
alone.

<a id="pulse-relations"></a>
## 5. The structure is in the relations

The law writes relations and nothing else of a medium: which pairs can
relate is supplied. What it writes is the inside of an organization.

**What adds (proved).** By the first statement of
[Proposition 19](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-levels), for
any set of units and any forms the sum of `h_i dx_i/dt` over the set is
the sum of their flows to their sinks and to the units outside, and the
relations inside the set do not appear. When the forms of the set are
equal that is the flow of one unit: its inverse rate is the sum of
theirs, its sink conductance the sum of theirs and its relation with an
outside unit the sum of theirs. Its form is their mean, each counted by
its inverse rate. Inverse rates, sink conductances and relations add. The
capacity does not, and neither does the rate.

**The NFR in these terms (definition).** An NFR is a unit at a stated
scale ([ontology](EMERGENT_ONTOLOGY.md#nfr-definition)). In the law that
is a unit, or a part of a medium taken with the relations among its
units. The remesh gives the unit of the next scale, and the same law runs
the medium of the parts.

**How far a part is a unit (proved and observed, with a wall).** A set of
equal units is a unit of the law. A part of an even cut, in which every
unit has as many pairs with each other part, is a unit with numbers of its
own, and a part of a cut that is not even is not defined without the parts
around it ([Proposition 62](FLOOR_PARTS.md#floor-rule-parts)). The wall is
not in what the exchange keeps: under a rule that keeps the sum of the
inverse rates the units at the edge of a part still meet the exchange and
those inside it do not
([look](FLOOR_RULES.md#floor-rule-survey-conserves)). Obligation E8 of the
[chain](CHAIN_PROGRESS.md#chain-board) stays in part.

<a id="pulse-coherence"></a>
**Coherence (definition).** The coherence of a medium is the share of its
full relations that it holds: the sum of the relations of its pairs over
the sum of their full conductances. Read on the pairs of one unit it is
the coherence of that unit in its medium, read on the pairs inside a part
that of the part, and read on the pairs that join two parts the coherence
between them. A [reader](../src/tnfr/pulse/readers.py) gives the four.

A relation is what the write remembers of the resonance of its two units:
at a share of one the weight of its last write, and at a smaller share a
mean of its writes in which each earlier one counts less. So the coherence
of a medium is the resonance of its pairs, each counted by its full
conductance. It reads what the law has written, and a medium that is not
written keeps what its start gave it.

**Proposition P4 (coherence).**

1. It lies between zero and one, and no symmetry of the law moves it: it
   is a ratio of conductances, which a shift or a dilation of the forms and
   a scale of time leave as they are and a scale of every conductance
   multiplies alike.
2. It adds: the coherence of a medium is the mean of the coherence inside
   its parts and of the coherence between them, each counted by the full
   conductance of its pairs, and the coherence between the parts of a cut
   is the coherence of the medium of those parts.
3. At a share of one, in a settled medium, every pair inside a part holds
   its full conductance, and a pair between two parts holds the weight of
   their lag, which is zero from a quarter turn.

*Proof.* A relation lies between zero and its full conductance, since a
write moves it toward a part of that conductance. (2) Both sums are sums
over pairs, and the [remesh](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-recursivity)
gives two parts the sum of the relations and the sum of the full
conductances of the pairs between them. (3) A medium is settled when its
units repeat one cycle in which each emits once and takes that period, so
the periods of all its units are equal, across its parts as inside them.
The units of a part share their emissions, so their stages are equal when
they are written and the weight of their pair is one. Two parts stand a
lag apart, and the weight of the stages falls to zero at a quarter turn.

**What it reads on media at rest (declared reading).** A
[reading](PULSE_REST.md) of 160 runs of the set as it stands, declared
before its starts were run, on five media, two kinds of rates, full
conductances of 0.1 and 0.3 and shares of 1 and 0.1, on the exact kernel.
Of their last stretches 134 are at rest, 45 as one and 89 in parts. In
every one of them each pair inside a part holds its full conductance and
each pair between two parts the weight of their lag, as the third
statement proves at a share of one, and the pairs that hold their full
conductance, read alone, give the parts of the medium. So at rest the cut
of a medium is where a pair stops being whole. It is not where the
coherence falls to almost nothing, which an earlier look on 40 pilot runs
had read: in 20 of the 89 runs in parts a pair between two parts holds
more than a half of its full conductance, and one holds 0.99 of it
between two parts that stand 0.0024 of a turn apart. The coherence of a
medium in parts exceeds the share of its full conductance that lies
inside them by what the pairs between parts hold, 0.095 at most on those
runs. In a stretch that moves, a pair inside a part can hold as little as
0.14 of its full conductance: the read-out is one of media at rest.

**What it is not.** The read-out `C` of the earlier formalization is one
over one plus the mean magnitudes of the stored pressure and rate. It reads
how far a graph is from stillness, in the unit of form: the same state in a
chart with half the unit of form reads a higher `C`
([test](../tests/pulse/test_pulse_coherence.py)). A unit of the law is
never still, so `C` moves within every cycle and tells no organization from
another. It stays a diagnostic of the stored state of the engine.

<a id="pulse-operators"></a>
## 6. Operators occur

**Constitutive premise (revised 2026-12-09).** The events of the law and
the rules at its instants are the mechanisms of every transformation. An
operator names the function that an occurrence carries. A registered
stage is the atomic execution of an operator in the engine, and naming an
occurrence does not make it one.

For an occurrence a claim therefore says what condition on the unit and
its relations opened it, which rule or registered stage executed, and
what it changed. No selector takes part, and no quantity is read as a
share of its largest value over the graph.

The thirteen operators keep their registry, their tokens and their atomic
stages. What each does in the law is in
[the operators as executed](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-operators-as-executed).
In short:

| In the law | Operators |
| --- | --- |
| A registered stage executes at an occurrence of the law. | Emission (AL) at every event. Expansion (VAL), Coherence (IL) and Silence (SHA) in the exchange. |
| A rule of the law carries the function, and the registered stage is not executed. | Mutation (ZHIR): the gate. Self-organization (THOL): the write of relations. Recursivity (REMESH): the remesh. Resonance (RA): the weight of the write, through the registered phase affinity. |
| No occurrence in the set as it stands. | Reception (EN), Coupling (UM) and Dissonance (OZ), which execute in declared options. Contraction (NUL) and Transition (NAV), which the line reduces. |

That a function is carried by a rule and not by its registered stage is
open work on that operator, not its integration. The founding document
gives each operator activation conditions on the state of the node, and
it gives them no numerical threshold.

A latent stretch after an emission, the node at rest that the founding
document gives Silence, was read in three forms that add no number
([Proposition 66](PULSE_LATENT.md#pulse-latent-forms) and its
[reading](PULSE_LATENT.md#pulse-latent-outcome)). None is a rule of
Silence for the law and none is taken. A unit that keeps a relation
cannot be silent toward the rise that it carries, and the write and the
gate carry what a latent node asks, but for a form that stands still.

<a id="pulse-grammar"></a>
## 7. The grammar is a language

**Definition.** The grammar of the canon is the language of the law: the
set of the words that its occurrences write for a unit. The registered
rules U1 to U6 are read on those words and can be checked on a run as it
executes. They select no occurrence.

**What is established.** With Emission as its only stage, the words of
the law are admitted, and the grammar refuses every Mutation and every
Self-organization named on them. With Coherence and Dissonance executed
as context it admits the breaks of the gate and a part of the writes
([Proposition 42](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-grammar-words)).
Used as a gate, in which a refused occurrence does not act, it is another
law: it gave another organization in 47 of the 144 declared runs, and in
41 with Coherence read where a unit comes to rest
([gate](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-grammar-gate)). The canon
does not take that gate.

<a id="pulse-language"></a>
**The language of the set as it stands.** A unit executes Emission when it
emits, Expansion and then Coherence when the exchange raises it, and
Silence when the exchange lowers it. A unit that emits at an instant is not
raised at it, and a unit that does not emit is not lowered. The word of a
unit is therefore a sequence of the blocks `AL`, `AL SHA` and `VAL IL`,
and a [reader](../src/tnfr/pulse/readers.py) gives it from the record of a
run.

**Proposition P3 (the grammar on that language).**

1. The incremental grammar admits every word of those blocks, but for the
   first operation of the third statement.
2. If the law executed no Coherence, the grammar would refuse the third
   Expansion of a unit, whatever Emissions and Silences lie between the
   three: the debt of an Expansion does not expire.
3. The rule of initiation refuses the first Expansion of a unit exactly
   when its form is zero and it has no history.

*Proof.* The incremental grammar reads the last six operations of a node,
its debt and whether it ever executed Coherence. U2 counts one unit of
debt for a Dissonance, a Mutation or an Expansion, takes one back for a
Coherence or a Self-organization, and refuses what would carry the debt
above two. U4a and U4b read a Dissonance, a Mutation or a
Self-organization, U3 a Coupling or a Resonance, and U1a the first
operation of a node whose form is zero. (1) The debt is zero at the end of
every block and one inside the third, and no other rule reads the four
operators of the blocks. (2) Three Expansions with no stabilizer carry the
debt to three. (3) is U1a.

| Rule | On the language of the set as it stands |
| --- | --- |
| U1a, initiation | It reads whether a form is zero, and the law commutes with a common shift of every form, so the rule reads a chart and no state of the law. It is not exercised in the canonical chart, where every form lies above the sink. |
| U1b, closure | A rule on a word that ends. The word of a unit is a stream, and where a reader cuts it is no fact of the law. |
| U2, debt | Exercised by the Expansion of the exchange, and met by the Coherence that the law executes after it for that purpose. That stage leaves nothing in the state of the law. |
| U3, resonant coupling | The operators that it reads do not execute. Its bound is the reach of the weight of the write, so the law writes no relation beyond it: the write carries the function. |
| U4a and U4b, bifurcation | Not exercised: no Dissonance, Mutation or Self-organization executes. With the occurrences of the law named as operators they are: on the set as it stands by [Proposition P5](#pulse-named-words), and on the option of words by [Proposition 42](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-grammar-words). |
| U5, scales | Not exercised: the remesh is a rule of the law, and Recursivity executes as an advisory with a declared depth only. |
| U6, potential | A read-out of the drift of a potential and no rule on words. |

So the grammar exercises one rule on the set as it stands, and that rule
holds because the law executes the stage that it asks. The grammar
describes this language and constrains nothing in it.
[Tests](../tests/pulse/test_pulse_language.py) hold the three statements on
the checks of the engine, the first for every word of up to seven blocks,
and the word of a run against the operations that the engine kept.

<a id="pulse-named-words"></a>
**The named occurrences (definition).** Three rules of the set carry the
function of an operator that does not execute: the gate that of Mutation,
the write that of Self-organization, and the condition that an emission
does not fit in phase that of Dissonance. A
[reader](../src/tnfr/pulse/language.py) names them on the record of a
run, which the two executions of the law share. For a unit at an instant,
in order:

- its Emission, `AL`;
- `OZ` when that emission comes before the gate of its own cycle;
- `IL` when it takes the time since its last emission as its period, or
  `ZHIR` when, coming early, it returns to the period that it has alone
  from one that it had taken;
- `OZ` when it did not emit and an emission reaches it out of phase: the
  write read a weight of zero on every relation that it held with an
  emitter of the instant, and moved one of them;
- `THOL` when the write moved a relation of it, from `1e-9` of its full
  conductance;
- `VAL` and `IL`, or `SHA`, when the exchange raises or lowers it.

These are the names of the
[option of words](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-grammar-words),
read from the record and with two differences. That option excludes the
proportions and reads two units in phase on their stages alone. Here they
are in phase as the write of the set reads them, on their stages and on
their periods in their whole proportion: the set holds no other reading,
and a name that read the stages alone would name a condition that no rule
of the set reads. And the option names an emission out of phase on every
relation that a unit holds, however small, where the reader asks that the
write moved one: at a share under one a relation that the write lowers
never reaches zero, and what is left of it under `1e-9` of its full
conductance is no relation that an emission reaches. Where the option
runs with a write that reads the stages alone, and while no relation has
fallen that low, the reader names what it named and the grammar decides
what it decided, occurrence by occurrence. The reader executes nothing:
the canon does not take the grammar as a gate, so a refusal is what the
grammar says of an occurrence and nothing that happens to it. It reads
the grammar with the history of seven operations that the engine keeps
for a node by default.

**Proposition P5 (the language with its named occurrences).**

1. *Blocks.* At an instant a unit that emits writes `AL`, `AL IL`,
   `AL OZ` or `AL OZ ZHIR`, then `THOL` if the write moved a relation of
   it, then `SHA` if a pair of it has a unit that did not emit. A unit
   that does not emit writes `OZ THOL` if an emission reaches it out of
   phase, or `THOL` if the write moved a relation of it otherwise, and
   then `VAL IL` if a pair of it has an emitter.
2. *What the grammar reads.* It holds for a unit the operations that it
   admitted, its debt and whether it executed Coherence. No rule refuses
   an Emission, a Silence or a Coherence. U2 refuses a Dissonance, a
   Mutation or an Expansion exactly at a debt of two. U4a refuses a
   Dissonance or a Mutation exactly when no Coherence or
   Self-organization lies among the last six operations of the unit. U4b
   refuses a Mutation or a Self-organization exactly when no Dissonance,
   Mutation or Expansion lies among its last three, and a Mutation of a
   unit that never executed Coherence. No other rule reads these words.
3. *What follows for the occurrences.* (a) A reception whose Dissonance
   is admitted has its write admitted. (b) A unit that takes its period is
   refused the write of that instant, unless the operation before its
   Emission was a Dissonance or a Mutation. (c) A unit that returns from a
   period that it took in the same word, having emitted at most twice at
   the time at which it took it, is refused by no rule but U2: its
   Dissonance is admitted at a debt of one or less, and its Mutation
   exactly at a debt of zero. A unit that emitted more often at that
   time, as happens where its pairs hold several times its sink
   conductance, has written Emissions with no Coherence since, and U4a
   can refuse its Dissonance and its Mutation. (d) Of the stages that the
   law executes the grammar refuses one only: an Expansion of the
   exchange on a unit at a debt of two.
4. *At rest.* In a medium at rest the word of a unit is made of the
   blocks `AL IL`, `AL IL SHA` and `VAL IL`, and the grammar admits it
   whole once two emissions of the unit have paid the debt that it may
   carry.

*Proof.* (1) The first block is the definition, with the four things
that a unit does with its period: none at a first emission or at a second
one at one time, taken, kept, or returned to. An emission that reaches a
unit out of phase moves one of its relations by its definition, so its
`OZ` comes with a `THOL`. The exchange moves one step at every pair with
one emitter. (2) U2 counts one unit of debt for a Dissonance, a Mutation
or an Expansion, takes one back for a Coherence or a Self-organization
and refuses what would carry the debt above two. U4a reads the last six
operations and U4b the last three, with the earlier Coherence that a
Mutation asks. U1a reads a form of zero, which no chart of the law tells
apart, and U3 reads Coupling and Resonance. (3) (a) Its Dissonance is
then the operation before its write. (b) The three operations before that
write end with its Emission and its Coherence. (c) It took that period at
an emission before this one, with a Coherence, which no rule refuses.
Since then it emitted once more at the most, at that same time, writing
`AL`, a `THOL` where the grammar admitted it and a `SHA`, and at every
other instant it did not emit. A block of a unit that does not emit has
four operations at most, and what the grammar recorded of it holds a
Coherence or a Self-organization: a `VAL` comes with its `IL`, and by (a)
an admitted `OZ` with its `THOL`. So a Coherence or a Self-organization
lies among the last four operations before its Emission, and U4a, which
reads six, refuses neither its Dissonance nor its Mutation. That
Dissonance stands before its Mutation, so U4b does not refuse it either.
With two emissions more at that time, each with its `SHA`, six
operations with no Coherence stand before its Dissonance. And a word
that begins after the unit took that period, as that of a run continued
from a memory and read alone, holds no Coherence of it. (d) By the second
statement. (4) A medium is at rest when its units repeat one cycle in
which each emits once and takes that period. The write then reads the
same stages and periods at every cycle and moves no relation. A relation
on which it reads a weight of zero is none at a share of one, and under
`1e-9` of its full conductance after enough writes at a smaller one, so
no emission reaches a unit out of phase. A Coherence takes one unit of
debt back, and a unit emits once in a cycle.

| Rule | On the words with their named occurrences |
| --- | --- |
| U2, debt | A unit runs into debt at an early emission, by one, and at a break, by two. An emission that it takes pays one, and so does a write that the grammar admits. The stages of the exchange leave it as it was, the Coherence paying what the Expansion adds. At a debt of two the Expansion is refused, and its Coherence pays one. |
| U4a, handler | Met by the Coherence of the last taken period, while the unit has emitted once more at the most at that time, and by that of every rise of the exchange. It refuses the Dissonance of a unit whose last six operations are Emissions, Silences and refused occurrences. |
| U4b, context | It admits a write only on a unit in dissonance, on one that just broke or on one that the exchange just raised. A unit that emits in turn and takes its period is refused its write. |
| U1a, U1b, U3, U5, U6 | As on the [language of the stages](#pulse-language): none reads these words. |

So with its occurrences named the grammar has something to say, and
almost all of it about the write. The write of the set moves a relation
wherever the resonance of its two units moves. The grammar admits a
Self-organization only after a destabilizer. The two agree where an
emission reaches a unit out of phase, on a unit that has just emitted
early or broken and on one that the exchange has just raised, and
nowhere else. What the grammar never refuses, on the runs of the
[declared reading](PULSE_REST.md#pulse-rest-outcome), is in the outcome
of that reading. [Tests](../tests/pulse/test_pulse_language.py) hold the
naming to the live grammar of the staged law on two runs at a share of
one, the second statement to the checks of the engine on every word of
up to three instants, the premise of the third on words and on a run in
which a unit emits three times at one time, and the others on a run in
which three units break.

<a id="pulse-numbers"></a>
## 8. The numbers

The law has four symmetries: a common shift of every form, sink and
floor; a common dilation of them with the boost; a scale of every
conductance, with every rate divided by it; and a scale of every rate,
with every time divided by it. They leave five numbers without dimension
([Proposition 64](FLOOR_NUMBERS.md#floor-rule-numbers)).

| Number | Status |
| --- | --- |
| The sink ratio, `1 - 1/e` | A premise of the paradigm, which identifies the capacity of a unit alone with the rate of its events. |
| The quarter turn of the gate and of the two weights | Supplied: the configured bound of U3. A tolerance. |
| The rise of the exchange, `1 + 1/(4 pi)` | Supplied: the registered step of Expansion. A tolerance. |
| The full conductance of a pair over the sink conductance | Tied to the quarter turn since 2026-12-15: the one at which the wave of one relation holds a unit as far as its gate lets it, 0.3133. The tie is a premise. |
| The share of a step of the write | Supplied by the set, and kept as the memory of a relation. |

One tolerance can stand for the three: on the line where they are one
the declared media still rest and are cut
([Proposition 65](PULSE_TOLERANCE.md#pulse-tolerance-line) and its
[reading](PULSE_TOLERANCE.md#pulse-tolerance-outcome) of 880 runs). The
set takes one for its relations, the quarter turn, and does not tie the
step of the exchange to it, which is counted by pair and holds apart
pairs that the tolerance admits
([decision](PULSE_TOLERANCE.md#pulse-tolerance-decided)). Three numbers
stay supplied, and nothing gives them a value. The
other registered constants of the engine, the weights of the default
pressure, the thresholds of the selector, the gains of the phase rule and
the rails of capacity, are settings of the earlier formalization and no
numbers of the canon.

<a id="pulse-constants"></a>
**The constant of the flow, the turn, and where `pi` stands.** The owner
asked on 2026-12-09 whether `pi`, the one constant that the earlier
reduction of constants left, has a place in the paradigm.

The flow is of first order, so its solutions are exponentials and its own
constant is `e`. With the capacity as the rate of the flow, a unit alone
falls by the factor `e` in the time one over its capacity, and the sink
ratio `1 - 1/e` says that it emits once in that time. The cycle of a unit
has a unit of its own, the turn, and the law reads every angle as a share
of a turn: the stage, the quarter of the gate and of the two weights, the
lags and the windings. The exact models of the set read `pi` in one
number, the registered rise.

`pi` is the measure of half a turn in radians. It is a constant of a
dynamics where an angle enters a sine or a cosine, as in a base of second
order, whose modes have the period `2 pi` over their rate. The
[second-order branch](#pulse-second-order) of the founding document is
such a base, and so is the image of coupled phases that the document
names: there the quarter turn is where the cosine of a difference of
phase changes sign. The law of this canon is not such a base. `pi` appears
in it in three places, and none is a constant of its dynamics.

1. *A chart.* The engine stores a phase in radians. The law multiplies a
   stage by `2 pi` to write it, and divides the registered bound of U3,
   `pi/2`, by `2 pi` to read a quarter of a turn.
2. *What the capacity counts.* Read as an angular rate in radians, the
   capacity of a unit alone gives the sink ratio `1 - e^(-2 pi)` in the
   place of `1 - 1/e`
   ([Proposition 31](FLOOR_PRESSURE.md#floor-rule-level)). The owner took
   the count of events.
3. *One supplied number.* The rise of the exchange stands at its
   registered value, `1 + 1/(4 pi)`, a selected fraction.

Besides `PI` itself, the earlier formalization writes 38 of the 62
registered names of its
[constants](../src/tnfr/constants/canonical.py) as expressions in `pi`, in
21 values, and that module says of them that a policy written as a
fraction of `pi` is no derivation. The reduction to `pi` gave those values
one symbol and left each of them a choice: the form of an expression and
the place where it is used are selected. The symmetries of a law count its
numbers, and writing one of them with `pi` removes none.

Two things would make `pi` a result. A medium whose written relations give
a distance of two dimensions, the same in every direction, would have `pi`
as the count around a circle of it over the count across. No medium of the
law has such a distance (obligation E4). A base of second order would have
`pi` as the turn of its modes, and that branch is not examined.

*A lead on the rise.* The tolerance of one step of the exchange,
`1 - 1/g`, and the sum of relations at which the wave holds a unit that
far, `S(1/g)`, are equal at one rise. That point is `t = 0.073735` with
`S(1 - t) = t`, where `g = 1/(1 - t) = 1.079605`, a number built from `e`
alone. The registered rise is 1.079577: its step, 0.079577, lies 3.4 parts
in ten thousand below the step of that point, 0.079605. Nothing derives
that the two tolerances are equal, and other simple expressions land as
near, so the agreement is a lead and no result. On the
[line of one tolerance](PULSE_TOLERANCE.md#pulse-tolerance-line) that
point is the one at which the full conductance equals the tolerance.

<a id="pulse-premises"></a>
## 9. What is supplied and what is open

Supplied to every run: the medium, which says which pairs can relate; the
rates and the forms of its start; and the numbers of section 8.

Premises of the law that no step derives: the sink ratio as an identity
of capacity and rhythm; the exchange of capacity and what it keeps, the
product of the two rates of a pair; the registered values of the quarter
turn and of the rise.

Open, with the obligation that each answers to, in the
[board of the chain](CHAIN_PROGRESS.md#chain-board): where the rates come
from (E1), what tells one organization from another (E2), a distance that
grows (E4), a largest rate along relations (E5), an object that moves and
lasts (E6), the unit of a cut that is not even (E8), the supplied
numbers (E10), and whether the write of the set and the grammar can be
brought to agree (the first link).

<a id="pulse-second-order"></a>
**The second-order branch of the founding document.** Its section on an
advanced formalization (pp. 238 to 241) extends the nodal equation to a
second derivative of the form in time, equal to the square of the
frequency times a Laplacian of a coherence potential over neighbors
weighted by resonance, plus a structured disturbance that Dissonance and
Mutation generate, and derives it from an action. The potential is built
from the coherence matrix of the node, and the document gives no relation
between it and the form, so the branch is not a closed equation for the
form. It shares with the law a Laplacian over relations that resonance
writes and the events of the operators. It is an open alternative and no
part of the canon. What would tell the two bases apart is stated: a
second-order linear base has eigenfrequencies and superposition, and a
flow of first order with events has neither.

<a id="pulse-earlier-formalization"></a>
## 10. The earlier formalization in these terms

| Term | In the earlier formalization | Here | What becomes of its results |
| --- | --- | --- | --- |
| Nodal equation | The flow row, taken as the whole continuous dynamics. | The balance of events and flow. The row is the flow between events. | The theorems on the row hold between events and for any model that has no event. |
| `nu_f` | A stored capacity under rails, which an adaptation rule draws to the mean of the neighbors. | The rate of the events of a unit. The stored capacity is the chart `d/h`. | Results on capacity keep their model. The identity of the two holds for a unit alone. |
| `DeltaNFR` | A weighted mix of a phase term, a form term, a capacity term and a topology term, which four operators also write. | The pressure of the form term alone, computed. The reorganization of an event is its boost. | The mix is a model of the earlier formalization. Read on the stage, its phase term takes an organization apart ([look](FLOOR_RULES.md#floor-rule-survey-channels)). |
| Phase | A stored coordinate that a rule draws to the mean of the neighbors and of the whole graph. | The stage of a unit, read from its memory. | Results on primitive phase keep their models. U3 is read on stages. |
| Coherence `C` | One over one plus the mean magnitudes of pressure and rate. | The share of its full relations that a medium holds. | `C` stays a diagnostic of stillness and establishes no organization. |
| Sense Index, selector | Read-outs normalized by maxima over the graph, and thresholds that select operators. | Not part of the law. | Policies of the earlier formalization. |
| Operators | Applied by a selector or a supplied word. | Occurrences of the law, or functions carried by its rules. | Their registry and stages stay. Their studies on supplied words are results on supplied opportunities. |
| Grammar | The admission of every word, and a premise of every transformation. | The language of the law, read on its words. | Its rules stay as executable checks. |
| NFR | A node, or a nested node that Self-organization creates. | A unit, or a part with its relations. | The registered nested node is not the unit of a part ([levels](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-levels)). |
| Constants | Selected fractions of `pi`. | Five numbers without dimension, each with its status. | Settings of the earlier formalization. |

The native relational flow and the four
[pillar records](RESEARCH_PROGRAM.md#foundational-pillars) bind one prepared
model of the earlier formalization, with a primitive phase and no event.
They stay results on that model.

<a id="pulse-evidence"></a>
## 11. Evidence and limits

- The balance and its corollaries are proved above. The
  [readers](../src/tnfr/pulse/readers.py) of the engine read their terms
  on a run and on a graph. The reader of the balance takes its three terms
  from one record, so their sum is an identity and tests nothing.
  [Tests](../tests/pulse/test_pulse_readers.py) hold what can fail: every
  form of a run jumps at the emissions of its unit alone, by the boost;
  between two events every form follows the nodal row, integrated apart
  from the law with the rates and the relations that the record gives;
  two equal units that emit as one emit at their rate; the flow of the
  engine is the outflow over the inverse rate; a set of units adds its
  inverse rates and drops the relations inside it; and a unit can emit
  twice at one time, each time in an instant of its own.
- The law agrees with exact models on the declared cases of each chapter
  of the line, and the set as it stands on units with relations
  ([tests](../tests/operators/test_floor_law_edges.py)). The
  [canonical entry](../tests/pulse/test_pulse_law.py) follows the exact
  model of the set in its own chart, gives the same events in another
  chart and keeps every form inside the bounds of Proposition P2.
- The two executions of the law are held to each other by
  [tests](../tests/pulse/test_pulse_kernel.py). The kernel is held first
  to what owes it nothing: the period of a unit alone, the nodal row
  integrated apart by a matrix exponential, dense samples of every margin
  before the first crossing that it finds, on 40 random states and more,
  and the exact model of the set in seven cases on six media, five of
  them over 400 instants. It then
  writes the record of the staged law, occurrence by occurrence, on media
  that both run, within the error of the step of that law, and each
  continues a run of the other, a medium of domains included. In a medium
  whose pairs hold three times the sink conductance three units each emit
  twice at one time, in two instants, in both. Where a unit that has not
  emitted at an instant and one that has both stand at their level after
  a write, the first emits in the instant and the second waits, as in the
  exact model: on five units in both executions, and on a medium of 64
  units of which every pair can relate, at a full conductance of 0.3,
  where the whole medium emits five times at its first time. The two
  leave on the graph the same forms, capacities, relations and clock, the
  stage of every unit at the end as its stored phase, and the stored
  pressure of the form row. The agreement is that of the declared cases:
  the search of Proposition P6 cannot step over a crossing of the closed
  form, but the rounding of that form carries no certificate, and the
  staged flow none of its step.
- The naming of the occurrences is held by
  [tests](../tests/pulse/test_pulse_language.py) to the live grammar of
  the staged law on two runs of its option of words, at a share of one
  and with a write that reads the stages alone, and the second statement
  of Proposition P5 to the checks of the engine on every word of up to
  three instants. What the grammar admits of the words of the set
  is counted on the runs of the [declared reading](PULSE_REST.md#pulse-rest-words),
  at its media and numbers.
- The coherence of a medium is held by [tests](../tests/pulse/test_pulse_coherence.py)
  to sums made by hand, to the medium that the remesh returns for a cut
  and to two units that emit as one. What it reads on media at rest is
  held by the declared reading, on its 160 runs and no others.
- What a medium does beyond the hold of one domain depends on its start
  and on the supplied numbers
  ([ledger](EMERGENCE_LEDGER.md#ledger-status)).
- The reading of the founding document is a reading. That document holds
  several formalizations, and it establishes no law.
- No statement here is compared with measurements.
