# A floor on the pressure in the floor rule set

This chapter belongs to the [floor rule set](FLOOR_EMISSION_ORGANIZATION.md),
whose [ledger](EMERGENCE_LEDGER.md) tracks its stages. It holds the floor
that the owner took on 2026-12-03 as the direction of the line, and the
sink ratio adopted on 2026-12-04.
[Relations that follow resonance](FLOOR_RESONANT_RELATIONS.md) build on it.
The set is not canonical. Each statement is marked as proved, as observed
on a model at stated parameters, or as open.

<a id="floor-rule-pressure-floor"></a>
## The rule, and a pair

The floor of the set reads the form of a unit. The historical founding
document of the paradigm states its thresholds on the reorganization of a
node, its `DeltaNFR`, and names resonance, a shared frequency and phase, as
what keeps a node ([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-historical-founding-document-and-the-floor-rule-set)). This chapter
reads the floor on the pressure of a unit instead of on its form and
records what follows. The owner decided on 2026-12-03 to take this floor
as the direction of the line, beginning with the family of floors between
the two. Every result of the [main chapter](FLOOR_EMISSION_ORGANIZATION.md) was
obtained under the floor on form and stays as it is. The
[tests](../tests/operators/test_floor_pressure_threshold.py) use the exact
model, and [others](../tests/operators/test_floor_pressure_threshold_engine.py)
the research law.

**The rule.** Write

$$P_i=g_i\,(x_i-s)+\sum_j k_{ij}\,(x_i-x_j)$$

for the outflow of a unit. It is minus its pressure times its total
conductance, and the unit falls at its intrinsic rate times it. A unit
emits when its outflow falls to `g_i (f - s)`, the value at the floor of a
unit alone. Without relations this is the floor on form. The rule reads the
pressure of its own node, which the nodal equation already reads, and
through it the forms of its relations.

**Proposition 23 (a pair under a floor on pressure).** Take two equal
units with `q = k/g` and let `D` be the difference of their forms when the
lower one emits.

1. The emission opens the other unit at once exactly when
   `D <= q X / (1 + 2 q)`. Both then rise by `X` and keep their difference.
2. After a joint emission the difference is multiplied over each cycle by
   `exp(-(1 + 2 q) a T)`, with `T` the time to the next emission, which is
   close to `(1 - rho)^(1 + 2 q)`. Emitting together is attracting: the two
   forms converge and the period tends to `T_0`.

*Proof.* Measure forms from the sink and write `m` for their mean. The
outflows over `g` are `m + (1/2 + q) D` and `m - (1/2 + q) D`, so the lower
unit emits when `m - (1/2 + q) D = f - s`. The outflow of the other unit
over `g` is then `(f - s) + (1 + 2 q) D`, and the emission lowers it by
`q X`. It is at or below its level exactly under the stated inequality.
After both have risen the mean is higher by `X` and the difference is
unchanged, and the outflow of the first emitter stands `X` above its
level, so it does not emit again. Between events the difference decays at
the rate `a (1 + 2 q)`, as in the proof of Proposition 1.

Under the floor on form a small lead grows over a cycle by the factor `mu`
of [Proposition 1](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-alternation). Here it shrinks. The raised
form of a relation enters the two rules with opposite effects: it raises
the form of the other unit, away from a floor on form, and it lowers its
outflow, toward a floor on pressure.

**Observed**, at `rho = 1/2`.

| Case | Under the floor on pressure |
| --- | --- |
| Pair, leads of 0.02, 0.2, 0.5 and 0.8 of the boost, `q` of 0.1, 0.3, 0.5 and 0.9 | Every start ends emitting together, with the period of a unit alone and equal forms. Under the floor on form the same pair alternates. |
| Equal units on a path of four, rings of six and twelve, a star of five, a complete support of five, a random tree of twenty and a random graph of degree three with twenty units, three starts each | One common emission of every unit, with the period of a unit alone and equal forms. |
| Ring of twelve, rates spread by ten percent | One common emission, at the rhythm of the fastest unit within one percent. |
| Ring of twelve, rates spread by thirty percent | No common emission. |
| Pair at `q = 0.3`, one unit slower | Held together at a slowdown of 0.1, and not at 0.2. |

## The family between the two floors

Let the floor read the sink term of a unit and the share `lambda` of its
relations: a unit emits when
`g_i (x_i - s) + lambda sum_j k_ij (x_i - x_j)` falls to `g_i (f - s)`. At
`lambda = 0` this is the floor on form and at one the floor on pressure.
The flow keeps every relation whole. The method is the firing map of two
relaxation oscillators, whose double iteration is the return map of a pair
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#relaxation-oscillators-and-the-floor-on-pressure)).

**Proposition 24 (the family between the two floors).** Take two equal
units, with `n = 1 + 2 q` and `c = 1/2 + lambda q`.

1. An emission opens the other unit at once exactly when the difference of
   the two forms is at most `lambda q X / (1 + 2 lambda q)`. Inside that
   window the difference contracts every cycle as in Proposition 23. For
   every `lambda > 0` emitting together is attracting, in a window that
   grows with `lambda` from zero.
2. In the alternating state the unit that does not emit stands
   `d = X E / (1 + E)` above the other, with `E = exp(-n a tau)` and the
   half period `tau` given by `(B + X/2) exp(-a tau) = B`, where
   `B = (f - s) + c d`. The map that takes that difference at one emission
   to the difference at the next has there the slope

   $$h'=-\frac{\dfrac{1}{X-d}+\dfrac{n\,c}{B+X/2}}{\dfrac{1}{d}-\dfrac{n\,c}{B}} ,$$

   and the alternating state attracts exactly when `|h'| < 1`.
3. To first order in `q` the alternating state attracts exactly when

   $$\lambda<\lambda_0(\rho)=T\Bigl(\frac{1}{\rho}-\frac{1}{2}\Bigr)-1,\qquad T=\ln\frac{1}{1-\rho} .$$

*Proof.* The first statement is the proof of Proposition 23 with
`lambda q` in place of `q` in the outflows, while the difference still
decays at the rate `a n`. For the second, after an emission the emitter
stands `X - d` above the other unit. Over the half period the difference
decays to `d' = (X - d) exp(-n a tau)` and the mean falls from `B + X/2`
to `(f - s) + c d'`. Eliminating `tau` gives
`d' = (X - d) ((f - s + c d') / (B + X/2))^n`, whose derivative at
`d' = d` is the stated slope. The return map is the double iteration of
this map, so its slope is `h'^2`. For the third, the slope is `-1` at
`q = 0` for every `lambda`, where `exp(-a tau)` is `(1 - rho)^(1/2)`. The
term of first order in `q` of the condition `|h'| = 1` is linear in
`lambda` and vanishes at `lambda_0`.

At `lambda = 0` the square of the slope is the slope of the return map
recorded [earlier](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-alternation), 0.916 and 0.757 at `q` of 0.5
and 0.9. The exact model meets the slope by a difference quotient within
`1e-5`.

| Sink ratio `rho` | 0.2 | 0.35 | 0.5 | 0.65 | 0.8 | 0.9 |
| --- | --- | --- | --- | --- | --- | --- |
| `lambda_0` | 0.004 | 0.015 | 0.040 | 0.090 | 0.207 | 0.407 |

At `rho = 1/2` the critical share is 0.044, 0.054, 0.063 and 0.085 at `q`
of 0.1, 0.3, 0.5 and 0.9. So the alternation of the set holds only while
its floor reads a few percent of its relations at most, and `lambda_0`
stays below one up to a sink ratio near 0.98. Observed at `q = 0.5`: just
below the critical share a pair started at its alternating state kept it,
and started close it ended together, two states. Above the critical share
every start tried ended together.

## A write of pressure as a move of form

**Proposition 25 (a write of pressure).** Let a unit have the pressure `p`
and let `x*` be the conductance-weighted mean form of its neighbors, sink
included. With those neighbors held, the form at which its pressure is
`c p` is `x* + c (x - x*)`: the unit moves toward that mean for `c < 1`
and away from it for `c > 1`, and its outflow is multiplied by `c`. For a
unit without relations the move is a move of its angle by `ln(1/c) / T`
turns.

*Proof.* The pressure is `x* - x`, and the outflow is minus the pressure
times the total conductance. Without relations `x*` is the sink form and
the chart of the [phase](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-phase) gives the angle.

The registered Coherence (IL) multiplies the stored pressure by
`pi/(pi + 1)` and the registered Dissonance (OZ) by its reciprocal. As
moves of form they are inverse to each other. At `rho = 1/2` Coherence
advances a unit alone by 0.399 of a turn and Dissonance sets it back by
the same. Under the floor on pressure a unit that Coherence brings to its
level emits.

## In the research law

`run_floor_emission` takes the share as `pressure`. A unit that an
Emission stage brings to its floor emits in a further stage at the same
time. Runs of a pair at shares of one and of 0.03, of a ring of five, of a
complete support of four at a share of one half and of a path of three
unequal units agree with the exact model, event by event.
`write_floor_pressures` and `commit_floor_pressures` carry a written
pressure into the form of a unit. With them the registered Coherence
stage, run without a pressure refresh, moved a unit alone from 0.3 to
0.699 of a turn, and the registered Dissonance stage, which the grammar
admits after it, returned it. The move is a rule of the law, as the
[dilation](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-phase) of a move of phase is.

## Unequal rates under the floor on pressure

**Proposition 26 (a slower unit follows).** Let two units have the rates
`a` and `(1 - delta) a` under the floor on pressure. After a joint emission
at which the slower unit stands `D` above the faster, the two fall by the
linear flow until the outflow of the faster one is at its level, where the
difference is `F(D)`. The state in which the pair emits together at every
emission is the fixed point `D*` of `F`, and it exists exactly when `D*`
is at most the window `q X / (1 + 2 q)` of Proposition 23.

*Proof.* The level of a unit and the window depend on forms and
conductances and not on rates, so the first statement of Proposition 23
holds as it stands. A joint emission raises both units and keeps their
difference. The state repeats exactly when the difference returns to the
value it had, and the emission of the faster unit opens the slower one
exactly when that value fits the window.

At `rho = 1/2` the slowdown that a pair holds is 0.068, 0.180, 0.270 and
0.404 at `q` of 0.1, 0.3, 0.5 and 0.9. The exact model holds a pair just
below those values and loses it just above. Within two percent they are

$$\delta\approx\frac{\rho}{1-\rho}\;\frac{q}{1+2q}\;\frac{1-(1-\rho)^{1+2q}}{T} ,$$

the window over the growth of the difference in one cycle, less the share
that the flow removes. The [sweep](#floor-rule-pressure-sweep) holds that
estimate within two percent up to a sink ratio of one half, and at 0.8 it
is too large by up to 17 percent. Under the floor on form the flow of a
relation held about one percent of its coupling, and the holding event a
quarter.

**Observed beyond it.** A pair locks at a ratio of whole numbers, as
unequal relaxation oscillators do ([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#relaxation-oscillators-and-the-floor-on-pressure)). At `q = 0.3` and a
slowdown of one half the slower unit emits once for two emissions of the
faster, each time together with it. At a slowdown of 0.2 it emits six
times for seven. The [sweep](#floor-rule-pressure-sweep) finds that
locking at couplings of 0.3 and 0.9, and not always at 0.1.

**Observed on supports**, at `q = 0.3`, a sink ratio of one half and one
start each.

| Support | Outcome |
| --- | --- |
| Ring of twelve, rates spread by ten percent | One common emission, at the rhythm of the fastest unit. |
| Ring of twelve, six units of rate 1 and six of rate 0.55 | Two domains, each emitting as one. The fast domain emits twice for one emission of the slow, the second time together with it. Each domain is faster than its units alone. |
| Path of eight, rates stepping down from 1 to 0.44 | Five domains, with rhythms in the ratios 15:13:11:9:7. |

Outside the tests, a ring of twelve and a random graph of degree three
with rates spread by thirty percent or more ended in domains of one to
three units and no common emission. Unequal capacities are what
differentiates an organization under this floor: domains that emit as one
unit, locked to one another at ratios of whole numbers. The founding
document calls the first a pure resonance and the second a harmonic one
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-historical-founding-document-and-the-floor-rule-set)).

## The exchange of capacity under the floor on pressure

Under the floor on form the
[exchange of capacity](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-capacity-exchange) never ends: units
that hold their emissions apart receive at every event. Under the floor on
pressure a unit receives only from an emission that did not open its own.
These are finite observations on the exact model, with the registered
rise of Expansion.

| Case | Outcome |
| --- | --- |
| Pair at `q = 0.3`, slowdown of 0.3, beyond its tolerance | Twenty steps within 24 events, then none. The rates stand in the ratio 0.951, inside the tolerance, and every emission is joint. |
| Pair at `q = 0.3`, slowdown of one half | Sixteen steps, then none, at a ratio of 0.923. |
| Ring of twelve, rates spread by thirty percent | One common emission after about five hundred steps. The extreme rates stand in the ratio 1.18, from 1.82. |

In each case the product of the rates is kept, as
[Proposition 14](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-capacity-exchange) says. The exchange moves
capacity from fast units to slow ones until they emit together, and then
it stops. The research law executes it with the floor on pressure: thirty
events of the first pair agree with the exact model, and its Expansion,
Coherence and Silence stages run only at the emissions of a single unit.
The Emission stages of one instant are one event of the law.

## The conductance law and the holding event under the floor on pressure

Under the floor on form the [conductance law](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-conductance-law)
keeps conductance between units whose forms differ and starves it inside a
group. Under the floor on pressure units come together, so the law has less
to keep. These are finite observations on the numerical model, for a pair
started with a conductance of 0.3 and a law of rate 0.5. The
[tests](../tests/operators/test_floor_pressure_relations.py) hold them.

| Case | Outcome |
| --- | --- |
| Equal units, gain of 0.5 or 2, started apart | They emit together, and their relation decays to nothing. |
| Unequal units, gain of 4 | The pair emits together at every emission. Its relation rests at 0.122, 0.222 and 0.400 for slowdowns of 0.05, 0.1 and 0.2. |
| Unequal units, slowdown of 0.05, gain of 2 | The relation rests near 0.07, too weak for a joint emission. The two units share a rhythm and emit at different instants. |
| Unequal units, slowdown of 0.2, gain of 1 | No common rhythm. |

The relation that the law keeps is the one that the difference of its two
units asks: none between equal units, and between unequal ones a
conductance that grows with their slowdown. Above a gain between two and
four it holds them in one emission.

The holding event keeps a narrower part. The floor on pressure opens a
unit inside its window, `q X / (1 + 2 q)`, and the
[holding event](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-holding) acts inside the gate of U3, which is
wider at a weak coupling. At `q = 0.1` a unit slower by 0.15, beyond the
tolerance of Proposition 26 and inside the quarter of Proposition 9, lost
the common rhythm without the event. With it the faster unit led every
event and the slower one took its form. Under this floor the event is no
longer what brings equal units together. It is a wider tolerance for a
slower unit at a weak coupling.

The research law runs both under the floor on pressure and agrees with the
numerical model on
[one run of each](../tests/operators/test_floor_pressure_relations_engine.py).

## A rule for Coherence and Dissonance

The founding document gives Dissonance a condition: an incoming emission
that does not fit in phase. On the phase of the set that is a rule. After
an emission, a unit related to the emitter that did not emit executes
Dissonance when it lies outside the gate of the emitter, and Coherence
when it lies inside. With the registered factors and the move of
Proposition 25, the exact model of a pair at `q = 0.3` took this many
events to its first joint emission.

| Lead of the first unit, in boosts | 0.05 | 0.15 | 0.3 | 0.45 | 0.6 |
| --- | --- | --- | --- | --- | --- |
| No operator | 1 | 1 | 1 | 6 | 2 |
| Dissonance outside the gate | 1 | 1 | 1 | 1 | 2 |
| Coherence inside the gate | 35 | 3 | 1 | 6 | 12 |

- **Dissonance** sets a unit back by 0.399 of a turn, which from most
  positions outside the gate lands it inside. One Dissonance, and the pair
  emits together.
- **Coherence** advances a unit. Inside the gate a unit that has just
  emitted is carried away from the emitter, so the registered write
  lengthens the way to a joint emission.
- **The two cancel.** For a unit alone they are opposite moves of its
  angle, in any order, between two of its emissions.
- **The grammar**, executed on a unit of the set. Dissonance is refused
  without Coherence or Self-organization in the recent context of the
  unit. Two Dissonances are admitted and a third is refused until a new
  stabilizer. Four Emissions in between do not age the handler.

The rows of the table are those of a sink ratio of one half. At the
[adopted ratio](#floor-rule-derived-ratio) a Dissonance outside the gate
no longer shortens the way of the pair.

Under such a rule U2 and U4 would act on moves of form: a unit could be
set back only after it has stabilized, and twice at most. The rule is not
adopted in the research law. Its Coherence half works against the
resonance that it should stabilize, and for a unit alone the Coherence
that the grammar asks and the Dissonance that follows it cancel. What the
founding document gives to Coherence, a reorganization that comes to rest
and a phase adjusted to the environment, is what the floor on pressure and
the [step of phase](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-phase) already do.

**Proposition 27 (Coherence after an Emission).** Let Coherence write the
factor `c` on the pressure of a unit that has just emitted.

1. Without relations the unit then stands at the height `c h` above its
   sink. Its Emission followed by Coherence is the Emission of a set whose
   sink ratio is `1 - (1 - rho)/c`, and its period is `T_0 - ln(1/c)/a`.
2. For two equal units that emitted together and execute Coherence in one
   stage, the mean of their heights is multiplied by `(c + q)/(1 + q)` and
   their difference by `(c (1 + 2 q) - q)/(1 + q)`.
3. Over the cycle that follows, the difference contracts by the factor of
   Proposition 23 times

   $$\frac{c\,(1+2q)-q}{1+q}\,\Bigl(\frac{1+q}{c+q}\Bigr)^{1+2q} ,$$

   which is one at `q = 0` and lies between `2 c - 1` and one.

*Proof.* By Proposition 25 the write multiplies the height of a unit alone
by `c`, and the fall from `c h` to the floor takes `ln(c/(1 - rho))/a`.
With a relation each unit moves toward the mean of its sink and of the
other unit, both reading the forms before the stage, so a height `u_i`
becomes `c u_i + (1 - c) q u_j/(1 + q)`. The cycle that follows is shorter:
the mean falls to the level in a time with
`exp(-a T) = (1 - rho)(1 + q)/(c + q)`, and the difference decays at the
rate `a (1 + 2 q)`.

At the registered factor that further contraction is 0.992, 0.976 and
0.942 of a cycle at `q` of 0.1, 0.3 and 0.9. After an Emission the
registered Coherence is therefore a change of the sink ratio of the set
for a unit alone, and between related units a weak further contraction of
their difference. A parameter of the set and its relations carry its
function. The registered stage, executed on two units that had emitted
together and carried into form, gave the two factors of the second
statement. With Coherence in the recent context of every unit the grammar
admits Dissonance. The research law executes that
[cycle](#floor-rule-cycle).

## Relations created under the floor on pressure

Under the floor on form a [created relation](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-assembly) needs
the holding event or the exchange of capacity to give its two units one
rhythm. This subsection runs the same rule of creation under the floor on
pressure, with no other event. A unit that reaches its level is offered
its possible partners, and the registered Coupling relates it to those
inside the quarter turn of U3 that no chain of relations joins to it. The
[tests](../tests/operators/test_floor_pressure_assembly.py) use an exact
model.

A creation now acts on the floor itself: it changes the outflows of its
two units before either of them rises.

**Proposition 28 (a creation under the floor on pressure).** Let a unit
stand at its level and let Coupling relate it, with `q = k/g`, to a unit
that stands `D` above it in form. Let `g m` be the height of the outflow of
that partner above its own level before the relation.

1. If `D >= 0` the emitter emits, and its emission opens the partner at
   once exactly when `m + q D <= q X`. For two units without relations
   `m = D`, and the condition is `D <= q X / (1 + q)`.
2. If `D < 0` the creation lifts the emitter above its level by `k |D|`.
   The partner emits in its place exactly when `m <= q |D|`, and for
   `|D| < X` its emission opens the first unit. Otherwise no unit emits at
   that instant.
3. Let the units have equal rates and let every component of the support
   emit as one, with equal forms. Every component then keeps the period of
   a unit alone, and the angle between two components does not change. No
   relation is created afterwards exactly when every pair of the medium
   that joins two components stands more than a quarter turn apart or
   emits at the same instant. On a complete medium the components then
   stand at three angles at most.

*Proof.* A relation of conductance `k` to a unit that stands `D` above
adds `-k D` to the outflow of the lower unit and `k D` to that of the
higher. In the first statement the emitter falls below its level and
rises by `X`, which takes `k X` from the outflow of its partner. In the
second the emitter stands `k |D|` above its level, and the partner stands
at or below its own exactly when `g m <= k |D|`. Its rise takes `k X`
from the outflow of the first unit. For the third, the relations of a
component with equal forms carry no flow, so each of its units falls as a
unit alone and reaches the floor of form with the others. The angles of
all units advance at one rate, and the admission of a creation reads their
differences alone. A pair of the medium inside the quarter turn is related
at the next emission of either of its units, since the relations inside a
component have a zero angle. A pair that emits at the same instant is not
offered. Four angles cannot stand more than a quarter turn from one
another on one turn: their four gaps would add to more than a turn.

The window of the first statement is wider than the window
`q X / (1 + 2 q)` of a standing relation, whose lower unit emits above the
floor of form. Behind the emitter it reaches
`ln(1 + (q/(1 + q)) rho/(1 - rho)) / T` of a turn, which is the quarter
turn of U3 at `q = 0.233` for `rho = 1/2`. Above that coupling every
partner that Coupling admits behind an unrelated emitter emits with it at
the event of its creation.

**A pair.** Two unrelated equal units inside the quarter turn become
related at the next emission of either, and they end emitting together
with no other event. At a conductance of 0.05 the first joint emission
came after 4, 8 and 14 events for a partner 0.1, 0.16 and 0.24 of a turn
behind the emitter, and after 1, 3 and 15 events for one 0.02, 0.1 and
0.24 ahead of it. Under the floor on form the same pair ends in
alternation. Two equal units outside the quarter turn keep their offset
and stay unrelated.

**Supports that form.** These are finite observations at `rho = 1/2`, with
creation alone unless stated, one draw of the rates and the stated starts.

| Medium and units | Conductance | Outcome |
| --- | --- | --- |
| Complete, twelve equal units, three starts | 0.05 | One tree of all twelve in two starts, and a tree of eleven with one unit 0.43 of a turn away in the third. Every relation is created in the first cycle, and each piece then emits as one. The trees are not stars: a later emitter reaches units of another tree. |
| Ring of twelve, equal units, two starts | 0.05 | Two pieces in one start and eight in the other. Each emits as one, and neighboring pieces stand more than a quarter turn apart. |
| Random medium of degree three, twenty equal units, two starts | 0.05 | One tree of all twenty and one common emission. |
| Complete of twelve, ring of twelve and random medium of twenty, rates spread by five percent | 0.05 | One tree that joins every unit, and no common emission. |
| The same three | 0.3 | One tree and one common emission. |
| The same three, rates spread by fifteen percent | 0.3 | One tree, and no common emission. |
| The same three at fifteen percent, and the complete medium at thirty, with the [exchange of capacity](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-capacity-exchange) | 0.3 | One tree and one common emission, within 160 events on the complete medium and within 440 on the other two. The exchange then stops. |

Equal units keep their rhythms, so two pieces that stand apart never meet.
Unequal rates carry the pieces past each other, and the pairs of the
medium come inside the quarter turn at some emission. Unequal rates are
what completes the tree, and the declared conductance decides whether the
tree emits as one.

The medium is a graph of possible relations and the gate of U3 makes the
admitted ones depend on the state, as the effective coupling graph of
oscillators whose coupling vanishes on an interval of phase differences
does ([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#state-dependent-supports-and-the-creation-of-relations)). The third
statement names the supports that no longer change on an open set of
states. The rule of the set differs from that graph in one way: a created
relation stays when its two units move apart.

`run_floor_assembly` takes the share as `pressure`. Eight runs
[agree with the exact model](../tests/operators/test_floor_pressure_assembly_engine.py)
in their events, in the relations created and their order and in the
pairs refused: two pairs, four units, three rings of six, five unequal
units and four with the exchange. On the rings a creation lifts its
emitter above its level, and the law then runs no Emission at that
instant. Every Coupling stage ran under live grammar with rejections
raised.

<a id="floor-rule-cycle"></a>
## The cycle of Emission, Coherence and Dissonance

The founding document gives a node a cycle. It emits, its reorganization
comes to rest, and a signal that reaches it out of phase puts it in
dissonance. The research law executes that cycle under live grammar.
The [tests](../tests/operators/test_floor_cycle.py) use an exact model, and
[others](../tests/operators/test_floor_cycle_engine.py) the research law.

**The rule.** After the Emission stages of an instant every unit that
emitted executes the registered Coherence. A unit related to an emitter,
which did not emit and stands outside the quarter turn of every emitter
among its relations, then asks for the registered Dissonance. Each write of
pressure is carried into the form of its unit, by Proposition 25.
Coherence moves a unit toward the mean form of its neighbors, its sink
included, by the factor `c = pi/(pi + 1)`, and Dissonance away from that
mean by `1/c`. Angles are read on the cycle that a unit alone then runs,
from the height `c h` down to its floor, which by Proposition 27 is the
cycle of a set with the sink ratio `1 - (1 - rho)/c`. The registered factor
leaves a rhythm only above a sink ratio of `1/(pi + 1)`, 0.24.

**Proposition 29 (what the grammar allows in the cycle).** Let a unit
execute Coherence after each of its emissions, and Dissonance when it asks
and the grammar admits it.

1. The handler rule U4a admits a Dissonance exactly on a unit that has
   emitted before.
2. Under the debt rule U2, over every stretch of its operators a unit
   executes at most two Dissonances more than Coherences. In the long run
   it cannot be set back more often than it emits.
3. A Dissonance on a unit of outflow `P` and total conductance `G` raises
   its form by `(1/c - 1) P / G`, which is `P / (pi G)` at the registered
   factor. It lowers the outflow of each related unit by its conductance
   times that rise, and a related unit that this brings to its level emits
   at the same instant.

*Proof.* U4a asks a Coherence among the last six operators of the unit. A
unit that has not emitted has executed none. By the second statement a
unit executes at most two Dissonances between two of its Coherences, so
its last Coherence stays among its last three operators. For the second,
the grammar keeps a debt for each unit that rises by one at a Dissonance
and falls by one, not below zero, at a Coherence, and U2 refuses the
Dissonance that would raise it above two. Over a stretch the debt rises by
at least the Dissonances less the Coherences. For the third, the outflow is
`G (x - x*)`, with `x*` the mean form of the neighbors, and the write takes
`x - x*` to `(x - x*)/c`.

**Observed**, at `rho = 1/2`, with the registered factor and both rules
unless stated.

| Case | Outcome |
| --- | --- |
| A unit alone | Its period is `ln(c/(1 - rho))/a`: 0.417, against 0.693 without Coherence. |
| Pair, twenty-five starts: events before the first joint emission, at worst | At `q = 0.1`: 50 without the cycle, 59 with Coherence alone, 9 with the cycle and 6 without the two rules. At `q = 0.3`: 19, 9, 2 and 2. Every start ends together. U4a refused 17 and 11 requests, and U2 none. |
| Pair with one slower unit: the slowdown that it holds | 0.104, 0.246 and 0.469 at `q` of 0.1, 0.3 and 0.9, against 0.068, 0.180 and 0.404 without the cycle. At that edge the difference of a joint emission fills the window of Proposition 23. |
| Path of four, stars of five and nine, rings of six and twelve, complete support of five, random graph of degree three and random tree of twenty; `q = 0.3`, three starts each | One common emission in every start, within twenty events per unit. |
| Star of five, `q = 0.3`, one start | The hub is set back twice and U2 refuses its next two requests. Its second Dissonance opens a leaf at the same instant. |
| Random tree of twenty, `q = 0.3`, one start, without U2 | A periodic state without end. One unit of degree four is set back 27 times for 3 emissions, while the others emit 9 or 10 times. With U2 the same start ends in one emission after 23 events, and after 49 with both rules. |
| Star of five, `q = 0.1`, two starts | No common rhythm within 3000 events. Dissonance goes on, U2 refuses over three hundred requests and the units emit at unequal rates. With Coherence alone the star ends in one emission. |
| Random tree of twenty, `q = 0.1`, one start | Three groups that each emit as one, at a short lag inside the gate, so that no Dissonance is asked. Three groups with Coherence alone as well. Without the cycle the tree reaches one emission within 300 events. |

The slowdown that a pair holds follows the criterion of Proposition 26.
The Coherence of a joint emission multiplies the difference of the pair
by the factor of Proposition 27, so the difference that returns at each
emission is smaller and the pair holds a slowdown larger by a sixth at
`q = 0.9` and by a half at `q = 0.1`. In these runs two events at most
shared an instant, and no unit emitted twice at one
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#events-at-one-instant-in-the-cycle)).

**In the research law.** `run_floor_emission` takes the factor as `cycle`.
Seven runs agree with the exact model: a unit alone, two pairs, two stars
of five, a ring of six and a path of three unequal units. They agree in
their events, in the units that executed Dissonance, in the units that the
grammar refused with the rule that refused each, and in the forms. The
debt and the operator history that the engine keeps for each unit are
those of the model. These choices are supplied.

- The law asks the live grammar before the stage. A refused unit keeps its
  form, and no other operator runs in its place.
- The propagation of the registered Dissonance to its neighbors and its
  noise are switched off: the rule asks one write on one unit.
- The two factors are configured for these stages alone, and the angle is
  read on the cycle of a unit alone.
- The cycle excludes Reception, the holding event, a consensus, an exchange
  and a conductance law. In the
  [exchange of capacity](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-capacity-exchange) the same law
  executes Coherence without carrying its write into form: the two
  readings of that operator are kept apart.

**What this decides.** The cycle of the founding document is executable in
the set, and the grammar acts on it. U4a lets a unit be set back only
after it has emitted, and U2 bounds how often. Coherence after an Emission
has a function of its own: it widens the tolerance of a pair for unequal
rates. The cycle is not adopted into the set. At a weak coupling it keeps
a star from a common rhythm and leaves a tree in groups, where the floor
alone reaches one emission. At the
[adopted ratio](#floor-rule-derived-ratio) both end in one emission, and
the cycle lengthens the way of a weakly coupled pair.

<a id="floor-rule-pressure-sweep"></a>
## A sweep under the floor on pressure

The results of this section rest on one sink ratio and on a few couplings
and starts. This subsection declares a sweep and then records its outcome.
The declaration was written before any of its runs. Each cell runs once,
and a cell that fails stays failed: no horizon is enlarged afterwards.

**Common to every run.** The exact models, the floor on pressure at a
share of one, sink conductances of one and the registered factors. A start
draws each form between 0.02 and 0.98 of a boost above the floor, with the
seeds 0, 1 and 2. A draw of rates is `1 + spread u`, with `u` uniform in
`[-1, 1]` and the seeds 72 and 73. Sink ratios: 0.2, 0.35, 0.5, 0.65 and
0.8. Couplings: 0.05, 0.1, 0.3 and 0.9.

| Regularity | Grid | Criterion |
| --- | --- | --- |
| A. Equal related units end in one emission | Every sink ratio and coupling; a pair, a path of 8, rings of 12 and 30, stars of 5 and 9, a complete support of 8, a random graph of degree three and a random tree of 20, and a torus of six by six; three starts | Within 200 events per unit, ten consecutive events that are each one emission of every unit. A cell holds when its three starts do. |
| B. The tolerance of a pair is where the difference of a joint emission fills the window, and the closed estimate of Proposition 26 gives it | Every sink ratio; couplings of 0.1, 0.3, 0.5 and 0.9 | The largest slowdown at which a pair started together emits together in the last 60 of 400 events, by bisection to `1e-4`. Just below it the difference of a joint emission is within two percent of `q X / (1 + 2 q)`, and the estimate is within two percent of the tolerance. |
| C. Beyond its tolerance a pair locks | Sink ratios of 0.35, 0.5 and 0.65; couplings of 0.1, 0.3 and 0.9; slowdowns of 1.5, 2.5 and 4 times the tolerance, where below 0.9 | A pair started together: within 4000 events the sets of emitters repeat with a period of at most 400 events over the last 1200. The same on the ring of twelve with two rates and on the path of eight with stepping rates of this section, from the first start, within 8000 events and with a period of at most 800 over the last 2400. |
| D1. The pieces that Coupling creates among equal units each emit as one | Sink ratios of 0.35, 0.5 and 0.65; created conductances of 0.05 and 0.3; complete media of 12 and 24, rings of 12 and 24, random media of degree three with 20 and 40; three starts | Within 150 events per unit, every piece emits as one in each of its last five emissions. |
| D2. Unequal rates complete one tree | The same ratios and conductances; a complete medium of 12, a ring of 12 and a random medium of 20; spreads of 0.02, 0.05 and 0.15; two draws and the first start | One tree within 300 events per unit. Whether it ends in one emission is recorded and is no criterion. |
| E. The cycle keeps regularity A | The grid of A without the sink ratio of 0.2, at which the registered factor leaves no rhythm | The criterion of A. The tolerance of a pair under the cycle is recorded on the grid of B. |

**Known before the sweep**, at `rho = 1/2`. A held at a coupling of 0.3 on
seven supports, and at 0.1 a star of nine failed it within 150 events per
unit in one of three starts. E held at 0.3 on eight supports, and at 0.1
it failed on a star of five and on a tree of twenty.

**Outcome.** The whole grid ran once: 1377 cells. The
[module](../tests/operators/_floor_pressure_sweep.py) owns the grid and
repeats it. The [tests](../tests/operators/test_floor_pressure_sweep.py)
run again every cell of A that failed and a sample of the others.

| Regularity | Outcome |
| --- | --- |
| A | Held in 195 cells of 200. At couplings of 0.3 and 0.9 it held in all hundred, within 13 events per unit. **Failed** on the star of nine at a coupling of 0.05, for sink ratios of 0.2 to 0.65, and in one start at 0.1 and a ratio of one half. |
| B | The criterion held in all twenty cells: at its edge the difference of a joint emission is within a thousandth of the window. The closed estimate is within two percent in thirteen cells, those at sink ratios up to one half and one at 0.65. **It failed** in seven: it is too large by 2 to 4 percent at a ratio of 0.65 and by 6 to 17 percent at 0.8. |
| C | **Failed in part.** A pair locked in 15 of the 20 cells that ran. It did not in five, each at a coupling of 0.1 or at 1.5 times its tolerance, and two of the lockings at 0.1 have periods over 300 events. The ring of two rates locked in eight cells of nine, and at a ratio of 0.65 and a coupling of 0.9 it emitted as one. The path of stepping rates locked in four of nine. |
| D1 | Held in 105 runs of 108. **Failed** on the complete medium of 24 at a created conductance of 0.05, in one start at each sink ratio: one tree of all twenty-four that did not emit as one. In all 108 runs the pieces that the medium joins stand more than a quarter turn apart, and a complete medium kept two angles at most. |
| D2 | Held in all 108 runs: one tree. |
| E | Held in 130 cells of 160. The cycle **lost** the common emission in 27 cells where it holds without the cycle, and gained it in one. It held in all forty cells at a coupling of 0.9 and in 37 at 0.3. At 0.05 and 0.1 it held in 53 of 80, and at the sink ratio of 0.35 in 7 of those 20. It loses trees, stars and paths first. |

Under the cycle the tolerance of a pair is wider in all sixteen cells, by 3
percent at a ratio of 0.8 with a coupling of 0.9 and by 133 percent at 0.35
with 0.1, and its edge fills the same window.

Read after the sweep, and no declared regularity: a created tree emitted as
one exactly in the runs where the largest slowdown between two of its units
is at most the estimate of a pair at the created conductance, in 107 runs
of 108.

**What the sweep decides.**

- One emission of equal units holds over the sink ratio from a coupling of
  0.3. Below it a hub with many leaves does not reach it within the
  horizon, on a supplied star and on a large created tree.
- The criterion of Proposition 26 is exact over the grid. Its closed
  estimate is a statement for sink ratios up to one half.
- The locking of a pair beyond its tolerance is a statement for couplings
  from 0.3. At 0.1 the pair kept long periods or none within the horizon.
- Unequal rates completed one tree in every run. Whether it emits as one
  follows the tolerance of a pair at its conductance.
- The cycle widens the tolerance of a pair everywhere and keeps one
  emission of equal units only at a strong coupling. It stays an option.

<a id="floor-rule-pressure-events"></a>
## Events do not accumulate

A law that changes relations at emissions needs the emissions themselves
to be well posed. The [tests](../tests/operators/test_floor_pressure_events.py)
hold the three statements on six supports, two of them with relations
stronger than the sinks.

**Proposition 30 (events do not accumulate).** Let the support and its
conductances be held under the floor on pressure, and let no unit start
below its level. Write `K_i` for the total conductance of the relations of
a unit and `S` for the sum of `(x_i - s)/r_i` over the units.

1. At one instant a unit emits at most once. After the emissions of an
   instant every unit that emitted stands at least `X g_i` above its level
   in outflow.
2. Every form stays above the floor and at most at
   `max(M_0, f + X max_i (1 + K_i/g_i))`, with `M_0` the largest form at
   the start.
3. In a time `T` the units emit at most `r_max (B e^(c T) - S_0)/X` times
   in all, with `S_0` the value of `S` at the start, `B` its value when
   every form stands at the bound of the second statement and
   `c = max_i r_i g_i`.

*Proof.* The rise of a unit adds `X (g_i + K_i)` to its own outflow and
takes `k_ij X` from each unit related to it. Until the first rise of an
instant no outflow is below its level. So once every unit of a set `E` has
risen, the outflow of one of them stands above its level by at least
`X g_i` plus `X` times its conductance to the units outside `E`, and it
does not rise again. For the second, between events the largest form
falls, as its relations and its sink pull it down. A unit emits with
`(g_i + K_i) x_i <= g_i f + sum_j k_ij x_j`, so its form is then at most
`theta_i f + (1 - theta_i) M`, with `theta_i = g_i/(g_i + K_i)` and `M`
the largest form at that instant, and after its rise at most
`max(M, f + X/theta_i)`. The relations of the lowest unit do not raise its
outflow, so it stands above the floor while it is above its level. For the
third, the relations cancel in `S`, which between events falls no faster
than at the rate `c S`, and each emission adds at least `X/r_max` to it.

The statement holds for a held support. Relations that Coupling creates
change outflows at an instant, and a forest has at most `N - 1` of them.
Under the [cycle](#floor-rule-cycle) a Dissonance raises a unit that did
not emit, and the first statement is open there. With a relation as
strong as two sink conductances on a star, the forms of the model pass the
configured bound of form of the engine, where the research law stops as
it declares.

<a id="floor-rule-level"></a>
## The level of the floor

The floor, the boost and the sink of a unit are supplied. The owner
selected on 2026-12-04 the question of what the set itself fixes of that
level. The [tests](../tests/operators/test_floor_level.py) hold the
statements below.

**Proposition 31 (the level of a unit alone).** Let a unit alone have the
capacity `nu`, a sink at `s`, a floor at `f` and a boost `X`.

1. On any support and under either floor, the set commutes with a common
   translation of every form, sink and floor, and with a common dilation
   of them about one point together with every boost. The flow therefore
   distinguishes no level of form, and a unit alone has one number without
   dimension, its sink ratio.
2. The unit emits `nu / ln(1/(1 - rho))` times per unit time. That is its
   capacity, counted in events per unit time, exactly at `rho = 1 - 1/e`.
   It is its capacity as an angular rate in radians exactly at
   `rho = 1 - e^(-2 pi)`.
3. At those two ratios the floor stands `X/(e - 1)` and
   `X/(e^(2 pi) - 1)` above the sink. The unit emits again when its
   outflow has fallen by the factor `e`, or `e^(2 pi)`, since its
   Emission.

*Proof.* The form row is linear in the forms and in the forms of the
sinks, it reads only their differences, and an Emission adds the boost.
For the second, the height above the sink falls as `e^(-nu t)` from
`X/rho` to `X (1 - rho)/rho`.

**What fixes the level.** By the first statement the form row can fix no
level: it has a scale of time, the inverse of the capacity, and no scale of
form. A level can only be a ratio of decay, and the one ratio that the row
offers is the decay over its own time. The founding document defines the
structural frequency as the number of coherent reorganizations per unit
of structural time, and the repository keeps its unit, the structural
hertz ([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-complete-reading-of-the-founding-document)). With an emission as that
reorganization, the capacity of a unit alone is its frequency exactly at
the first ratio. The phase model of the engine and the image of Kuramoto
that the founding document names take the capacity as the angular rate in
radians, which gives the second. The identification is a premise of the
paradigm and no consequence of the form row. It replaces the supplied
level by one of two numbers, and leaves the boost as the scale of form
and the sink as its origin.

For a unit with relations the capacity of the set counts its relations.
In a common emission it emits at its sink rate, which is its capacity
times the share of its sink in its total conductance. The identity is one
of a unit alone.

**Declared before its runs.** Both ratios run on the grid of the
[sweep](#floor-rule-pressure-sweep), with its couplings, supports, starts,
draws and criteria: regularities A, B, the two supports of C, D1, D2 and
E. Each cell runs once. Known before the runs, from the sweep at a ratio
of 0.65, which is close to the first: A held but for the star of nine at a
coupling of 0.05, the pair held slowdowns of 0.104 to 0.527, the ring of
two rates found no period at a coupling of 0.1, locked in two domains at
0.3 and emitted as one at 0.9, and E held but in three cells at a coupling
of 0.05. Nothing is known of the second ratio, which lies outside the
sweep.

**Outcome.** The 652 cells ran once.

| Regularity | At `1 - 1/e` | At `1 - e^(-2 pi)` |
| --- | --- | --- |
| A | Held in 38 cells of 40. **Failed** on the star of nine at couplings of 0.05 and 0.1. | Held in all 40, from the first events. |
| B | The pair holds slowdowns of 0.099, 0.250, 0.361 and 0.512 at couplings of 0.1, 0.3, 0.5 and 0.9, and its edge fills the window. The closed estimate is too large by 1 to 3 percent. | The pair holds a slowdown of 0.83 at a coupling of 0.1, and from 0.3 every slowdown tried, up to 0.95. |
| C, the two supports | The ring of two rates keeps two domains at couplings of 0.1 and 0.3, at 24 to 13 and at two to one, and emits as one at 0.9. The path of stepping rates found no period at 0.1 and 0.3, and at 0.9 it keeps two domains at three to two. | Both supports emit as one at every coupling. |
| D1 | Held in 35 runs of 36. The complete medium of 24 at a conductance of 0.05 failed in one start. | Held in all 36. A complete medium keeps two or three pieces. |
| D2 | One tree in 35 runs of 36. | One tree in 31 runs of 36. |
| E | Held in 35 cells of 40: in all thirty from a coupling of 0.1 and in five of ten at 0.05. The cycle gains the two cells of the star of nine that fail without it. | Held in all 40. |

**What the runs decide.** At the first ratio the set keeps both resonances
of the founding document. Equal units end in one emission, and unequal
ones in domains at ratios of whole numbers, within a finite tolerance. At
the second every support of unequal rates emits as one, and a pair holds
every slowdown tried from a coupling of 0.3: unequal rates no longer
differentiate an organization. The founding document asks a cooperation
without fusion. On this grid only the first ratio gives one. The choice
between the two identifications stays a premise. The owner adopted the
first on 2026-12-04, and a [later section](#floor-rule-derived-ratio)
carries the chapter to it.

At the first ratio the [cycle](#floor-rule-cycle) keeps one emission of
equal units in every cell from a coupling of 0.1, where at a sink ratio of
one half it lost a star and a tree.

**A unit with relations.** The level of a related unit is the level of a
unit alone. In its own pressure that is the share of its sink in its total
conductance times `X/(e - 1)`: a unit with more relations emits at a
smaller pressure. The registered thresholds add bounds and no value. The
registered precondition of Emission admits it below a form of 0.8, and
the form is bounded at one: the form at which a unit emits has to lie
below the first and its raised form below the second.

Read on its form, the level of a related unit is moved by its relations.
A unit emits at the form `(g_i f + sum_j k_ij x_j)/(g_i + K_i)`, the mean of
the floor of a unit alone and of the forms of its relations, weighted by
their conductances. A relation that has just risen raises the level of its
partner, which is the fast modulation of a threshold of coupled relaxation
oscillators ([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-sources-added-on-2026-12-04)). A related unit therefore
has no level of its own left to fix.

The identity of Proposition 31 reaches a related unit in one reading. The
founding document writes the reorganization of a node as a weighted sum of
differences with its neighbors. With that sum the capacity of a unit is
its intrinsic rate, which at the adopted ratio is its rhythm in a common
emission, for a sink conductance of one. The default pressure of the
engine is that sum over the total conductance of the unit, so its capacity
is larger by that total. What stays supplied is then no number of a unit.
The boost and the form of the sink are a scale and an origin that the
symmetry of the first statement leaves free, and the sink conductance is
the unit of conductance.

**What it changes.**

- The [prediction](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-requirements) of the set reverses: equal
  related units emit together. That is the behavior of pulse-coupled
  units, which the prediction sets apart from the set.
- A common rhythm needs no Reception, holding event or exchange of
  capacity, also on the irregular supports where the floor on form
  reached none. The exchange then stops by itself, the holding event
  remains a wider tolerance at a weak coupling, and the conductance law
  keeps between two units the relation that their difference asks.
- Coupling needs no companion event. A relation that it creates brings
  its two units to one emission. Equal units end in pieces that stand
  apart, and unequal rates complete one tree.
- The cycle of Emission, Coherence and Dissonance runs under live grammar,
  where U4a and U2 decide each Dissonance. Coherence after an Emission
  widens the tolerance of a pair. At a weak coupling the cycle keeps a
  star and a tree from one emission, and it is not adopted.
- A [declared sweep](#floor-rule-pressure-sweep) holds one emission of
  equal units in 195 cells of 200 and one tree from unequal rates in every
  run. It narrows the closed estimate of the tolerance, the locking of a
  pair and the reach of the cycle.
- The [level of the floor](#floor-rule-level) is no longer free for a unit
  alone. The form row fixes no level, and the identity of capacity and
  rhythm fixes the sink ratio at `1 - 1/e`, with the capacity counted in
  events per unit time. At the other value that the identity allows,
  every unequal support tried emits as one.
- With equal units nothing but one common emission was seen. Unequal
  rates differentiate an organization: domains that emit as one unit,
  locked at ratios of whole numbers.
- The level of the floor is a level of pressure. For a unit alone the
  identity of capacity and rhythm [fixes it](#floor-rule-level), and a
  related unit has no other. The boost and the sink are a scale and an
  origin that the symmetry of the set leaves free.

**The founding document and the set.** These are readings of a historical
text, which was read whole ([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-complete-reading-of-the-founding-document)).
They orient questions and prove nothing.

| In the founding document | In the set |
| --- | --- |
| The structural frequency is the number of coherent events of a node per unit time. | A unit emits at a rate proportional to its capacity. |
| The phase of a node is the stage of its cycle in which it stands, and two nodes couple when they are in phase. | The [phase](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-phase) is the angle of the form in its own cycle, and the rules of U3 read it. |
| Thresholds of existence, stability, mutation and collapse are stated on the reorganization of the node. | The floor of the set reads the form. This section reads it on the pressure. |
| Resonance, a shared frequency and phase, is the founding law, and its formal expression is that the phase of the field tends to that of the node. | Under the floor on form two units alternate, and a [holding event](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-holding) or a [step of phase](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-phase) brings them together. Under the floor on pressure they come together by the rule itself. |
| Coherence brings the reorganization of a node to rest, and Dissonance is activated when an incoming signal does not fit in phase. | The research law executes that [cycle](#floor-rule-cycle) under live grammar. At a sink ratio of one half it shortens the way of a pair to one emission and keeps a star and a tree from it at a weak coupling. At the adopted ratio the star and the tree end in one emission, and the way of a weakly coupled pair is longer. |
| The operator of a network is a weighted difference with the neighbors, on a neighborhood selected by coupling. | The default pressure of the set, on a support that Coupling can create. |
| Two nodes couple when their frequencies differ by less than a threshold. | The set derives that threshold: the tolerance of Proposition 26 for a held relation, and for a relation that [follows resonance](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-relations) the largest slowdown with a state of rest. For a domain it grows with its size. |
| Silence is a rest with a threshold of restart, and Transition is active when the variation of coherence falls below a threshold. | Under the floor on pressure a unit emits, relaxes and restarts when its pressure has fallen to a level. |
| The weight of a relation measures the resonance of its two nodes. | Under a [rule](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-relations) the conductance of a relation moves, at the emissions of its two units, toward a full value times the weight of their angle, read from the registered phase affinity. It is proved for a pair, swept on four media and executed by a research law. The [conductance law](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-conductance-law) follows the difference of two forms instead, and under the floor on pressure it starves the relation of units that emit together. |
| Dissonance accumulated without mutation or stabilization gives fragmented structures. | U2 forbids it. Without U2 a unit of a tree was held back without end. |
| Coupling asks a small phase difference and similar forms. | The registered stage [creates a relation](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-assembly) under those two conditions. Under the floor on pressure that relation alone brings its two units to one emission. |
| Expansion multiplies nodes in phase with their origin, Contraction condenses several forms into one pulse, and Recursivity repeats a pattern across scales. | The registered Expansion and Contraction dilate form and capacity. In the set a group forms around an emitter, a held group emits as one unit, and a [group is a unit of the same law](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-levels). |

**Open.** The critical share is derived for a pair. The
[sweep](#floor-rule-pressure-sweep) has one or two sizes for each kind of
support, and its failures were not followed beyond their horizon. That a
tree of equal units reaches one emission is observed and not proved. Why
Coherence after each Emission leaves a tree in groups at a weak coupling
is not derived. The events of a held support do not accumulate, by
Proposition 30, and under the cycle no such bound is proved. At the
adopted ratio a path of stepping rates showed no locking, and why the
cycle lengthens the way of a weakly coupled pair there is not derived.

<a id="floor-rule-derived-ratio"></a>
## The set at its derived sink ratio

The owner adopted on 2026-12-04 the first ratio of
[Proposition 31](#floor-rule-level), `rho = 1 - 1/e`, as the sink ratio of
the set: the capacity of a unit alone is then its rhythm, counted in events
per unit time. The propositions of this chapter are stated for any sink
ratio. Their numbers, and the finite observations beside them, were
obtained at the supplied ratio of one half, except in the two sweeps. This
section carries them to the adopted ratio. The adoption is a premise of the
line: it rests on the identification of Proposition 31 and on the runs of
its section, and it is no consequence of the form row.

**Declared before its runs.** The tests of this chapter are the record of
its statements at a ratio of one half. They run once more with the sink of
their exact model at the adopted ratio, `s = R - X/rho`, and with nothing
else changed in them: floors, boosts, mixes, starts, draws, horizons and
assertions as written. A statement holds at the adopted ratio when its
test passes. A test that fails is read once: a recorded number that moved
is recorded at its new value, and a changed outcome is recorded as
changed. No horizon is enlarged and no start is replaced.

- **Under the floor on pressure** every coupling is kept. That floor has
  no admissible range of couplings
  ([Proposition 30](#floor-rule-pressure-events)), and its sweep ran the
  same couplings at every ratio.
- **Under the floor on form** a coupling is admissible while
  `q n rho < 1 - rho`: `q n < 1` at a ratio of one half and
  `q n < 1/(e - 1)`, 0.582, at the adopted one. The tests on the exact
  model run twice: with their couplings as written, and with every
  conductance between two units of a supplied support multiplied by
  `1/(e - 1)`, which keeps its share of the admissible coupling. Gains of
  the conductance law, the conductances that it moves, created
  conductances and the relation of a nested child are kept in both runs.
- **In the research law** the tests run with their couplings as written.
- **Known before the runs.** The [robustness sweep](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-robustness)
  holds four regularities of the floor on form at sink ratios of 0.2 to
  0.8, and the grid of the [sweep under the floor on pressure](#floor-rule-level)
  ran at the adopted ratio. Nothing else of this chapter was run there.

**Outcome.** The runs took place once. The instrument replaces one
constant of the exact model, its sink, and changes no file. A control at a
ratio of one half, on three modules, gave the recorded results. The
[tests](../tests/operators/test_floor_adopted_ratio.py) of this section
build their models at the adopted ratio by its own argument, without the
instrument, and hold every number of the two tables below that is not a
closed form of another section.

| Tests | Run | Hold as written | Of the others |
| --- | --- | --- | --- |
| Exact models, floor on pressure | 91 | 56 | 35 read. Ten fix the turn of a unit at `ln 2` in their preparation and were measured again with a turn of one. The others are recorded numbers that moved and the changed outcomes of the table below. |
| Exact models, floor on form | 239 | 192 | 25 hold with their coupling at the same share of the admissible one. Of the last 22, nine fix the turn at `ln 2`, three compare the model with a closed form at the written coupling, nine are recorded numbers that moved and one is a changed outcome. They were read from their failing assertion and not measured again. |
| Research law | 118 | 100 | Each of the eighteen is a fixed horizon that now holds fewer events, a preparation that fixes the turn at `ln 2`, or a recorded number. None is a disagreement between an executed event and the exact model. |

The module of the [robustness sweep](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-robustness) sets its own
ratios and shares, so its second run decides nothing and is not counted.

**Closed forms.** Each is the formula of its section at the two ratios.

| Quantity | At one half | At `1 - 1/e` |
| --- | --- | --- |
| Fall of a unit alone, in its own time `1/(r g)` | 0.693 | 1 |
| Floor above the sink, in boosts | 1 | `1/(e - 1)`, 0.582 |
| Admissible `q n` under the floor on form, below | 1 | 0.582 |
| Bands of the [holding window](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-holding), in boosts above the floor | 0.189 and 0.682 | 0.165 and 0.650 |
| Mix that silences a unit driven by 2, 3, 5 and 8 emitters ([Proposition 6](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-roles)) | 0.414, 0.260, 0.149, 0.091 | 0.378, 0.230, 0.129, 0.078 |
| Range of Reception without flow at mixes of 0.05, 0.1 and the registered one (Proposition 11) | 0.063, 0.110, 0.188 | 0.073, 0.124, 0.203 |
| `F(rho)` of a weak flow (Proposition 12) | 0.0109 | 0.0332 |
| Coupling below which the phase step of Resonance and the push of Coupling hold a close pair ([Proposition 22](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-phase)) | 0.436 and 0.708 | 0.221 and 0.391, which are 0.38 and 0.67 of the admissible one |
| `lambda_0`, and the critical share at `q` of 0.1, 0.3 and 0.5 (Proposition 24) | 0.040; 0.044, 0.054, 0.063 | 0.082; 0.092, 0.115, 0.139 |
| Move of a unit alone by the registered Coherence or Dissonance, in turns (Proposition 25) | 0.399 | 0.276 |
| Contraction of the difference of a pair in one cycle at `q` of 0.1, 0.3 and 0.9 (Proposition 23) | 0.435, 0.330, 0.144 | 0.301, 0.202, 0.061 |
| Slowdown that a pair holds at `q` of 0.1, 0.3, 0.5 and 0.9 (Proposition 26, measured) | 0.068, 0.180, 0.270, 0.404 | 0.099, 0.250, 0.361, 0.512 |
| Sink ratio and period of the [cycle](#floor-rule-cycle) of a unit alone (Proposition 27) | 0.341 and 0.417, which is 0.60 of the fall | 0.515 and 0.724 |
| Conductance from which the gate of U3 lies inside the window of a creation (Proposition 28) | 0.233 | 0.198 |
| Weight by which an emitter holds back its relation in the [phase row](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-phase) | 1 | `e - 1`, 1.718 |

With a turn of one the phase row of Proposition 21 reads
`d phi_i/dt = r_i [g_i + sum_j k_ij (1 - exp(-(phi_j - phi_i)))]`. The
capacity of a unit alone is its rate in turns per unit time, which is the
identity of Proposition 31 read on the angle.

**Under the floor on pressure.** Couplings as written.

| Statement | At one half | At `1 - 1/e` |
| --- | --- | --- |
| A pair ends emitting together from every start tried, and equal units on seven supports end in one emission | Held | Held |
| A ring of twelve follows its fastest unit at a spread of ten percent and shares no emission at thirty | Held | Held |
| A pair at `q = 0.3` with one slower unit | Held at 0.1 and not at 0.2. Six emissions for seven at 0.2, one for two at 0.5. | Held at 0.24 and not at 0.26. Three for four at 0.3, one for two at 0.5. |
| A ring of six fast and six slow units | Two domains, two to one | The same |
| A path of eight with stepping rates | Five domains at 15:13:11:9:7 | **Changed.** The first four units share one rhythm. The other four stand near 0.79, 0.70, 0.60 and 0.50 of it, at no ratio of whole numbers, and the sweep found no period. |
| The [exchange of capacity](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-capacity-exchange) ends by itself | After 20 and 16 steps on a pair and about five hundred on a ring spread by thirty percent | After 3 and 7 steps on the pair, and 186 on the ring |
| The [conductance law](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-conductance-law) at a gain of four, for slowdowns of 0.05, 0.1 and 0.2 | The relation rests at 0.122, 0.222 and 0.400 | At 0.089, 0.167 and 0.309. The other three rows of that table hold, with a relation near 0.05 at a gain of two. |
| Dissonance outside the gate and Coherence inside it, for a pair at `q = 0.3` and leads of 0.05, 0.15, 0.3, 0.45 and 0.6 of the boost | No operator: 1, 1, 1, 6, 2 events. Dissonance: 1, 1, 1, 1, 2. Coherence: 35, 3, 1, 6, 12. | **Changed.** No operator: 1, 1, 1, 2, 0. Dissonance: 1, 1, 1, 8, 0. Coherence: as with no operator. A Dissonance no longer shortens the way. |
| A pair created at a conductance of 0.05, its partner 0.1, 0.16 and 0.24 of a turn behind and 0.02, 0.1 and 0.24 ahead | Together after 4, 8, 14 and 1, 3, 15 events | After 2, 4, 10 and 1, 3, 11 |
| Twelve equal units on a complete medium, three starts | Trees of 12, 12 and 11 with one unit apart | The same sizes, every relation within the first fall |
| A tree created at a conductance of 0.3 among rates spread by fifteen percent | No common emission | **Changed.** One common emission: the tolerance of a pair at that conductance now covers the spread. With the exchange the tree needs 62 steps, and 217 at thirty percent. |
| The cycle on a pair, at worst over twenty-five starts: without it, with Coherence alone, without the two rules, with both | At `q = 0.1`: 50, 59, 6, 9. At 0.3: 19, 9, 2, 2. | At 0.1: 36, 40, 35 and **100**. At 0.3: 10, 6, 2, 2. At a weak coupling the cycle under both rules lengthens the way. |
| The cycle on a star of five at `q = 0.1`, two starts | No common rhythm in 3000 events | **Changed.** One emission after 7 and 11 events. |
| The cycle on a tree of twenty at `q = 0.1` | Three groups | **Changed.** One emission, after 473 events, against 150 without the cycle. |
| The same tree at `q = 0.3` without the two rules | A periodic state without end, one unit set back 27 times for 3 emissions | **Changed.** One emission after 14 events. |

Proposition 30 and the factors of Proposition 27 do not read the ratio, and
their tests hold as written. So do the tests of creation on local media
and the supports of the cycle at a coupling of 0.3.

**Under the floor on form.** The one changed outcome: on a triangle a
single leader is no longer pulled back. Its lead grows by 1.011 at the
same share of the admissible coupling and by 1.048 at `q = 0.2`, where at
one half it shrank by 0.990. The corollary of Proposition 4 asks one order
to grow and both do. The finite observations of those sections were not
measured again one by one.

**What this decides.**

- The propositions hold at the adopted ratio, as they are proved for any.
  The set keeps its regularities under the floor on pressure: one
  emission of equal units, a tolerance for unequal ones, lockings beyond
  it, trees from creation.
- Everything that brings units together is stronger. A cycle contracts a
  difference by 0.20 at `q = 0.3`, against 0.33. A pair holds a slowdown of
  a quarter there, a created relation of 0.3 carries a spread of fifteen
  percent, and the exchange has less to move.
- The lockings of a pair stay at ratios of whole numbers. On the path of
  stepping rates none was found, where one half gave five domains.
- The [rule for Coherence and Dissonance](#floor-rule-pressure-floor) does
  not carry over: at the adopted ratio a Dissonance outside the gate
  lengthens the way of a pair where it shortened it.
- The [cycle](#floor-rule-cycle) loses its two failures at a weak coupling,
  the star and the tree, and the state without end that U2 forbids did not
  appear. It lengthens the way of a weakly coupled pair and of the tree,
  and fails five cells of the sweep at a coupling of 0.05. It stays an
  option.
