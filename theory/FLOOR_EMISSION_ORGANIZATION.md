# Emission at a local floor: rhythm, relations and reception

This chapter states one candidate set of primitives for self-organizing
systems of coupled units and what follows from it. The
[requirements](OPERATOR_MECHANISMS.md#target-class-requirements) R1 to R7 and
the [classification](OPERATOR_MECHANISMS.md#primitive-classification) of the
present primitives motivate it. Each statement is marked as proved, as
observed on a model at stated parameters, or as open.

The set is not canonical. It is executed by a
[research law](#floor-rule-engine-law) with two registered operators,
Emission (AL) and Reception (EN), and with three more in one of its
options. It reproduces none of the earlier operator
results, which consume phase, stored pressure or the selector. The
[emergence ledger](EMERGENCE_LEDGER.md) tracks the stages by which it may
become the reference dynamics, with what is open and what was withdrawn.

<a id="threshold-rule-decision"></a>
## The set

- **Form** `x_i` at each node.
- **Support**: symmetric positive conductances `k_ij`.
- **Capacity**: an intrinsic rate `r_i >= 0` times the total conductance
  `d_i` of the node.
- **Flow**: the default form row with its form term alone and its weight
  normalized to one. With that capacity it reads
  `dx_i/dt = r_i sum_j k_ij (x_j - x_i)`.
- **Emission**: when the form of a node falls to its floor, Emission (AL)
  raises it by its boost `X`. The rule reads the form of that node and
  nothing else.
- **Reception**: optionally, every node related to an emitter that did not
  emit then executes Reception (EN) with the emitters as its sources.

A node of zero capacity keeps its form. It is a held sink: the declared
medium of R1, with its own state and its own support. A unit is a node of
positive rate joined to a sink whose form `s` lies below the floor. Write
`g` for the conductance to the sink, `R` for the raised form, the floor plus
`X`, and `rho = X / (R - s)`.

The set has no phase coordinate. The position of a form between its raised
value and its floor is the phase of its rhythm. It has no stored pressure,
Sense Index or selector, and it needs no grammar rule. A common offset of
all forms, sink levels and floors leaves the law unchanged. Reversing the
sign of form gives the mirror image, a form that rises to a threshold and
is translated back. The [pair tests](../tests/operators/test_threshold_rule_pair.py)
use that image, and a [control](../tests/operators/test_floor_emission_graphs.py)
checks that the two agree.

<a id="floor-rule-capacity"></a>
**Why capacity carries the total conductance.** The default pressure is the
conductance-weighted neighbor mean minus the form, so for a capacity `nu_i`

$$\nu_i\,(m_i-x_i) = \frac{\nu_i}{d_i}\sum_j k_{ij}\,(x_j-x_i).$$

With a fixed capacity the pull of the sink has the rate `nu_i g / d_i`: a
unit with more conductance to other units falls more slowly, and any change
of a conductance changes the rhythm of its two units. With `nu_i = r_i d_i`
the pull of the sink has the rate `r_i g`, whatever the relations.
[`set_capacity_by_total_conductance`](../src/tnfr/research/floor_emission.py)
writes that capacity.

The statements below use the sink rate `a` and the ratio `q = k/g` of a
relation to the sink. In the set `a = r g`. With a fixed capacity `nu`
instead, `a = nu g / d`. On a regular support with equal conductances the
two choices differ by one common factor of time, and Propositions 1 to 4
hold for both.

### One unit: a rhythm from capacity

With one sink the form follows `x(t) = s + (x(0) - s) exp(-a t)`. For
`rho < 1` the unit fires with period

$$T_0 = \frac{1}{a}\,\ln\frac{1}{1-\rho}.$$

The firing rate is proportional to the intrinsic rate. For `rho >= 1` the
floor lies at or below the sink, the form never reaches it and the unit has
no rhythm. The period grows without bound as `rho` approaches one.

### Two equal units

Join each unit to its sink and to the other unit, and write `c = q a`.
Between events

$$\dot x_1 = a(s-x_1)+c(x_2-x_1),\qquad \dot x_2 = a(s-x_2)+c(x_1-x_2).$$

Assume `q rho < 1 - rho`. Then a form at its floor is still falling, so
every crossing is transversal. The unit that is lower leads: it emits
first. The statements of this subsection are without Reception.

**Proposition 1 (firing together is unstable).** The two units can fire
together with the period `T_0`. Let the first unit lead by a small form
difference `D` when the second has just emitted. At the next emission of
the second unit the lead is `mu D + o(D)` with

$$\mu = \frac{(1+q\rho)\,(1-\rho)^{2q+1}}{1-\rho-q\rho} > 1 .$$

*Proof.* The mean of the two forms obeys `dm/dt = a(s - m)` and the
difference decays at the rate `a + 2c`. Over the time `T_0` that the mean
takes to fall by `X`, the lead falls to `D exp(-(a + 2c) T_0)`. The leader
then emits and the follower lies that amount above its floor. The follower
falls at the speed `a(R - X - s) - cX` and the leader at `a(R - s) + cX`,
so the new lead is the old one times their ratio. With
`exp(-a T_0) = 1 - rho` this gives `mu`. For the inequality write
`f(q) = ln mu`. Then `f(0) = 0` and
`f'(0) = rho + rho/(1 - rho) + 2 ln(1 - rho)`, which vanishes at `rho = 0`
and has the derivative `(rho/(1 - rho))^2 > 0`. Also
`f''(q) = rho^2 [(1 - rho - q rho)^{-2} - (1 + q rho)^{-2}] > 0`. So `f`
is positive for every admissible `q > 0`.

**Proposition 2 (no approach to firing together).** The map that takes the
lead at one emission of the second unit to the lead at its next is
continuous and increasing on `(0, X)`. Transversal crossings make it
continuous. Each of its two halves, from one emission to the next, lets a
larger lead cross sooner and leave a larger difference, and exchanges leader
and follower, so their composition is increasing. The map lies above the
identity near zero and below it near `X`, by Proposition 1 applied to
either unit as leader. Every orbit therefore converges to a fixed point
inside the interval: a common rhythm with a nonzero lag.

<a id="floor-rule-alternation"></a>
**Proposition 3 (alternation).** Write `tau = a T_h` for a half period and
`E = exp(-(1 + 2q) tau)`. The pair alternates with half period `T_h` when

$$(1-\rho) + \frac{\rho E}{2(1+E)} =
\Bigl(1-\frac{\rho}{2}+\frac{\rho E}{2(1+E)}\Bigr)e^{-\tau}.$$

The unit that has just emitted then lies `X / (1 + E)` above the other, and
the mean form difference over a cycle is

$$\overline{|x_1-x_2|} = X\,\frac{1-E}{(1+E)\,(1+2q)\,\tau}.$$

*Proof.* Just after one unit emits, let the other lie `d` above its floor,
so the difference is `u = X - d`. The difference decays at the rate
`a (1 + 2q)`. After `T_h` the other unit reaches its floor and the roles
are exchanged, so `d = u E`, which gives `u = X / (1 + E)`. The mean of the
two forms obeys `dm/dt = a(s - m)` and falls from `(R + R - X + d)/2` to
`R - X + d/2` in that time, which is the displayed equation after division
by `R - s`. Its left side minus its right side is `-rho/2` at `tau = 0`
and tends to `1 - rho` for large `tau`, so a solution exists. The mean
difference is the average of `u exp(-a (1 + 2q) t)` over the half period.

The exact model started at this state repeats it: periods and forms agree
within `1e-9` at `q` equal to 0.2, 0.5 and 0.9. Uniqueness and stability
are observed, not proved.

**Finite observation.** At `rho = 1/2` and `q` equal to 0.05, 0.2, 0.5, 0.9
and 0.99, the iteration from a lead of `X/2` reached the alternation of
Proposition 3. At `q` equal to 0.5 and 0.9, starts at `0.02 X` and
`0.98 X` reached the same state. The slope of the map at that state was
0.997, 0.981, 0.916, 0.757 and 0.713. Its period is longer than `T_0`.

**Unequal rates.** At `rho = 1/2` the alternating state of two units with
unequal rates exists up to a relative rate difference of 0.0053 at
`q = 0.25`, 0.018 at `q = 0.5` and 0.063 at `q = 0.9`. Beyond it the faster
unit fires more often. The coupling needed for a common rhythm grows with
the difference of natural rhythms. A [later section](#floor-rule-unequal-rates)
derives the range at a weak coupling. An earlier count over a finite run
gave 0.068 at `q = 0.9`: just beyond the range a pair slips so rarely that
such a count misses it.

<a id="floor-rule-engine-law"></a>
## Realization in the engine

[`run_floor_emission`](../src/tnfr/research/floor_emission.py) runs the set
on the engine's own owners. It is a research law: supplied occurrence rules
for two registered operators, and not a canonical dynamics.

- **Flow.** The shared RK4 kernel advances the unit forms. Its rate is
  capacity times the default pressure, evaluated by the pressure owner on a
  detached rebuild of the consumed state. The law rejects a pressure that is
  not configured with its form term alone, and a Gamma source.
- **Opportunity.** A unit whose form reaches its floor within a tolerance,
  at a time located by bisection of the step. The request reads the form
  of that unit only.
- **Emission.** The registered Emission through the atomic pointwise
  stage, under live grammar and without replacement. Units that reach
  their floors at the same located time emit in one stage.
- **Reception.** With a declared mix, the registered Reception through the
  atomic neighbor stage, with the emitters of the event as the
  [explicit sources](STRUCTURAL_OPERATORS.md#reception-causal-sources) of
  each receiver. Receivers with the same sources share one stage.
- **Postconditions.** Each emitter rises by the declared boost and each
  receiver moves by the declared mix toward the mean raised form of its
  sources. No other form changes. Capacity, support and sinks are
  unchanged. The refreshed stored pressure equals the form row. A failure
  restores the graph.

Live grammar admitted every Emission and every Reception of the tested
runs. The tests of the [law](../tests/operators/test_floor_emission_law.py)
and of [Reception](../tests/operators/test_floor_reception.py) compare the
executed events with an exact arithmetic model that runs no engine code.
Times agree within `1e-7` at a step of 0.02 for a pair, for a pair that
fires together, for a triangle and, with Reception, for a pair and a star.
The numerical error of the flow is not certified.

<a id="floor-rule-small-graphs"></a>
## Small graphs

Take equal units, each joined to its own sink by a unit conductance, with
the conductance `q` on every relation between units and no Reception. The
[tests](../tests/operators/test_floor_emission_graphs.py) check
Proposition 4, its corollary and one instance of each observed state on the
exact model. The other observations come from the same model outside the
tests.

**Proposition 4 (two clusters).** On a regular graph of degree `n` with
`q n rho < 1 - rho`, split the units into a leading and a following cluster
such that every leader has `n_l` neighbors among the followers and every
follower has `n_f` among the leaders. Let each cluster fire together and
the leaders lead by a small `D` when the followers have just emitted. At
the next emission of the followers the lead is `mu D + o(D)` with

$$\mu(q_l,q_f) = \frac{(1+q_l\rho)\,(1-\rho)^{1+q_l+q_f}}{1-\rho-q_f\rho},
\qquad q_l = q\,n_l,\quad q_f = q\,n_f .$$

*Proof.* Inside a cluster the forms are equal, so the two cluster forms
obey the pair equations with the couplings `q_l a` on the leaders and
`q_f a` on the followers. The steps of Proposition 1 then give `mu`: the
difference decays at the rate `a (1 + q_l + q_f)`, the follower falls at
the speed `a (R - X - s) - q_f a X` and the leader at
`a (R - s) + q_l a X`.

**Corollary.** `ln mu(q_l, q_f) + ln mu(q_f, q_l) = f(q_l) + f(q_f) > 0`
with the function `f` of Proposition 1. In at least one of the two orders
the lead grows. Firing together is therefore unstable on every complete
graph, with one unit against the rest, and on every regular bipartite
graph, with one color against the other. On a triangle with `q = 0.2` a
single leader is pulled back, by the factor 0.990, and a single laggard
falls further behind, by 1.210. For a ring with an odd number of units no
such split exists, and the instability there is only observed.

**Observed states.** All at `rho = 1/2`, from random initial forms.

| Graph | Coupling | Settled state |
| --- | --- | --- |
| Complete graphs of three and four | 0.4 and 0.3 | The units fire equally spaced in time, a third or a quarter of a period apart, in either order. |
| Complete graph of five | 0.2 | The same within `1e-3` after 1500 events. |
| Rings of four to seven | 0.4 | A rotation: one neighbor lag `w/n` around the ring, with an integer winding `w`. Four units showed `w` of 1, 2 and 3, five showed 2 and 3, six showed 2, 3 and 4, and seven showed 3 and 4. |
| Paths of three and four | 0.1 to 0.45 | No common rhythm. With a fixed capacity the end units fire clearly more often than the inner ones. With the capacity of the set the counts still differ by a few in a hundred. |

On an even ring the winding `n/2` is the alternation of its two colors.
From prepared rotations on rings of four to nine at `q = 0.4`, a winding
whose neighbor lag lies between about a quarter and three quarters of a
period persisted, and a lag of one fifth or less gave way to one inside
that band. The edge of the band was not located. For phase oscillators on
a ring the linearization about a rotation with neighbor difference `Delta`
multiplies the diffusion operator of the ring by the coupling times
`cos Delta`, so with a negative coupling the rotations with a lag between
one quarter and three quarters are the stable ones. The observed band
agrees with that repulsive reference.

**Identity, formation and return.** The winding is the sum of the neighbor
lags around the ring. It is an integer, and it cannot change while no two
neighbors fire together. It is the candidate identity criterion for R3 on
a ring, as the cyclic firing order is on a complete graph. Every sampled
start reached one of the states of the table, so the organization formed
from states without it. A triangle in rotation returned to the same lags
after a kick of `0.4 X` to one unit.

**Loss of a relation.** With a fixed capacity, a ring of five in rotation
lost one relation and became a path. In one run its two end units then
fired 236 times and its inner units 176 over a thousand events. The common
rhythm ended and nothing in the flow restores it.

<a id="floor-rule-conductance-law"></a>
## A law for conductances

The statements of this section come from a
[numerical model](../tests/operators/_floor_conductance_model.py) and its
[tests](../tests/operators/test_floor_conductance_law.py), except where the
[engine](#floor-rule-conductance-engine) is named. Reception is off until
the last subsection.

### The law and its support

A potential support is a declared set of pairs of units. It is the medium,
in the sense of R1, that says which pairs can read each other. Each pair of
it carries a conductance `k_ij >= 0` that obeys

$$\dot k_{ij} = \varepsilon\,\bigl(\alpha\,|x_i-x_j| - k_{ij}\bigr).$$

The law reads the two forms and its own value. It is symmetric in the two
units and unchanged by a common offset of form. A conductance of zero grows
as soon as the two forms differ, so the law creates a relation. A
conductance falls to zero only between units whose forms stay equal, so the
law removes the relation between two units that fire together. No
conductance exceeds `alpha X`.

The opposite choice, a target that falls as the forms separate, never
removes a relation: the difference stays below `X`, so every conductance
stays positive. It does not meet R5 and is not pursued here.

**Slow fixed point.** When the law is slow against the rhythm, the
conductance of an alternating pair rests where `q = kappa w(q)`, with
`kappa = alpha X / g` and `w(q)` the mean difference of Proposition 3 over
`X`. Two units that start with different forms and no relation grew one,
settled into alternation and reached that conductance within `2e-3`.

### Rings and a complete support

All at `rho = 1/2`, with `alpha = 0.8` on rings and 0.5 on the complete
support, `epsilon = 0.2` and one start per case.

| Case | Fixed capacity | Capacity of the set |
| --- | --- | --- |
| Ring of four in alternation | Equal conductances stay equal and rest at `q = kappa w(2q)`. | The same. |
| Ring of five in rotation | Lost. The conductances spread by more than 0.02 and the units stop firing equally often. | Kept, with equal conductances and a neighbor lag of two fifths. |
| One relation of a ring of six or five set to zero | Not recovered in the cases run. | The conductance regrows and the units fire equally often again. Six units return to alternation. Five return to rotation, with the winding 3 after 2 in the case run. |
| Complete support of four | No common rhythm in the cases run. | The two relations between units that fire together vanish and four equal ones remain: a ring of four in alternation. |

On an even ring in alternation every relation joins the two colors and
sees the same form difference at every time. Equal conductances therefore
stay equal under any law that reads the pair, with either capacity, and
the ring is the pair of Proposition 3 with `2q` in place of `q`.

The research law runs the capacity of the set on a fixed support. On a path
of three its executed events agree with the numerical model within `1e-6`.

<a id="floor-rule-conductance-engine"></a>
### The law in the engine

`run_floor_emission` accepts a
[`ConductanceLaw`](../src/tnfr/research/floor_emission.py). Every edge
between two units is then a potential relation, also at zero conductance.

- **Owner.** No registered operator writes a conductance. The conductances
  are part of the state that the shared RK4 kernel advances with the forms.
  The write belongs to the flow, as a declared contract of this research
  law.
- **Pressure and capacity.** The default pressure is refreshed from the
  trial conductances at every stage, through the edge-version owner of the
  engine. The capacity of each unit keeps the ratio to its total
  conductance that it has at the start.
- **Rejections.** A negative conductance, a vanishing conductance outside
  a pair of units or without a declared law, and a rate or a gain that is
  not positive.
- **Reception.** A pair of zero conductance is no relation for Reception.
- **Failure.** The graph is restored with its conductances and capacities.

The [tests](../tests/operators/test_floor_conductance_engine.py) compare
the executed run with the numerical model over four units of time: a pair
that grows its relation from zero, a pair with Reception, a ring of five and
a complete support of four. Event times agree within `1e-8` and
conductances within `1e-9`. A step of the engine law costs a few
milliseconds, so the long runs of this section stay in the numerical model.

### With Reception

In the numerical model, with the capacity of the set, `rho = 1/2` and one
start per case.

- **A pair keeps its relation.** The settled conductance falls as the mix
  brings the forms closer: 0.196 without Reception, 0.163 at the registered
  default mix and 0.053 at a mix of 0.8, for `alpha = 0.8`. The emissions
  alternate throughout. The law does not undo what Reception does. It
  weakens the relation and never removes it below a mix of one.
- **A complete support of four is not pruned.** At the default mix all six
  relations stay, between 0.07 and 0.10, and the four units emit equally
  often. Reception keeps the forms apart, so no two units fire together.
- **The law changes the roles through the coupling.** With the
  conductances held at 0.3 the hub of a star of three leaves is silent at
  the default mix. Under the law they fall to about 0.16 and the hub emits
  again as often as the leaves.

### What the law decides

- **R5.** On a declared potential support the law creates, weakens and
  removes relations, reading two forms, and the research law executes it.
  Which pairs belong to the support is supplied.
- **R2 against R5.** With a fixed capacity the law detunes the units and
  ends the common rhythm on an odd ring and after a loss. The two
  requirements hold together only when the capacity of a unit follows its
  total conductance. This is why the set takes that capacity.
- **Winding.** A lost relation returns and so does the common rhythm. The
  winding of an odd ring need not return: it came back reversed.
- **Coupling.** The registered Coupling (UM) does not realize this law. It
  creates a relation in one event, and its U3 condition admits a pair whose
  phases lie within a quarter turn. Read the phase of a unit from its
  firing lag, which is a derived angle and no primitive phase. In the cases
  run the conductance was largest between units half a period apart,
  slightly smaller at two fifths, about a quarter of that between units a
  sixth of a period apart and zero between units that fire together.
  Coupling under U3 would admit the pairs this law starves or removes and
  reject those it holds at full strength.

<a id="floor-rule-reception"></a>
## Reception of the emitted form

After the Emission stage of an event, every unit that has a relation with
an emitter and did not emit executes Reception with those emitters as its
sources. With the mix `m` it moves to `(1 - m) x_j + m mu_j`, where `mu_j`
is the mean raised form of its emitting neighbors. A receiver rises, so
Reception carries no unit to its floor and an event is one Emission stage
followed by its Reception stages.

### A pair

**Proposition 5 (the pair with Reception).** After an event let the
emitter be at `R` and the other unit `u` below it, with `0 < u < X`. Then
the other unit emits next, and after that event the difference is

$$u' = (1-m)\,\bigl(X - u\,E(u)\bigr),\qquad E(u)=e^{-a(1+2q)\,t(u)},$$

where `t(u)` is the time the lower unit takes to reach its floor.

*Proof.* Between events the difference obeys `dD/dt = -a(1 + 2q) D`, so it
keeps its sign and the lower unit reaches its floor first, after `t(u)`,
with the other unit `u E(u)` above the floor. Emission raises the lower
unit to `R`. Reception moves the other from `R - X + uE` to
`R - (1 - m)(X - uE)`.

Three consequences follow.

- For `m < 1` the new difference is positive. Two related units with
  unequal forms therefore never emit together: they alternate, whatever
  the mix. They emit together only from equal forms, and at `m = 1`.
- Both forms rise at every event: the emitter by `X` and the receiver by
  `m` times its distance below `R`.
- With `m = 0` the map is the alternation of Proposition 3. Its fixed point
  is `u = (1 - m) X / (1 + (1 - m) E)`.

**Observed.** At `q = 0.5` and `rho = 1/2` the settled difference after an
event was `0.671 X` without Reception, `0.634 X` at `m = 0.1`, `0.572 X`
at the registered default mix `1/(pi + 1)`, `0.423 X` at 0.5, `0.189 X` at
0.8 and `0.049 X` at 0.95. The time between events grew with the mix and
stayed below `T_0`.

**The other reading.** If Reception read the emitter at its floor, before
its rise, a receiver at `x` would move to `R - X + (1 - m)(x - R + X)`,
which is above its floor. It would not emit either. In general a Reception
whose target `L` lies below the floor of a receiver carries a receiver
within `m (R - X - L) / (1 - m)` of its floor through it. With the emitter
as the only source the target is the raised form or the floor, and no
receiver is carried. A Reception that also averages the sink can have such
a target. It is not used here: the pull of the sink is already the flow.

### Small supports

All at `rho = 1/2` and `q = 0.3`, with one start per case.

| Support | Mix | Settled state |
| --- | --- | --- |
| Complete graph of three | default | The three units emit in rotation, equally often. |
| Path of four | none | No common rhythm. |
| Path of four | default | Every unit emits equally often. |
| Path of four | 0.6 | Each end unit emits twice for one emission of its inner neighbor. |
| Path of three | default | Every unit emits equally often. |
| Path of three | 0.6 | The middle unit never emits. The two ends emit equally often. |
| Star with three leaves | none | No common rhythm. |
| Star with three leaves | 0.1 | Every unit emits equally often. |
| Star with three leaves | default | The hub never emits. The leaves emit equally often. |

Reception does two things that the flow alone does not. On these three
small supports a small mix gives a common rhythm. On larger irregular
supports it does not, as the [sweep](#floor-rule-robustness) shows. A
larger mix splits the units into those that emit and those that only
receive: a unit whose neighbors raise it often enough never reaches its
floor. The [next section](#floor-rule-roles) derives when.

### What Reception decides

- **Firing together.** Reception of the emitted form does not make related
  units emit together, in either reading. It makes their forms rise
  together and brings them closer.
- **U3.** Take as the angle of a unit the share of the fall time of one
  unit on its sink, times a full turn. It is a derived angle and no
  primitive phase. For the settled pair above, the angle between the two
  forms was 0.49 of a turn at the registered default mix, 0.34 at a mix of
  0.5 and 0.14 at 0.8. A related pair lies inside the quarter turn of U3
  only at a mix well above the registered default, and its emissions
  alternate even then.
- **Roles.** A split into [emitters and receivers](#floor-rule-roles)
  appears. It is a candidate organization for R3.

<a id="floor-rule-roles"></a>
## Emitters and receivers

A unit that its neighbors raise often enough never reaches its floor. It
only receives. The [tests](../tests/operators/test_floor_roles.py) check the
proposition and one instance of each observation.

**Proposition 6 (a silenced unit).** Let a unit of sink rate `a` fall
toward its sink and be raised by Reception with the mix `m` at times spaced
by `Delta`, with its coupling to other units neglected against the sink.
Then its form just before each Reception converges to

$$s + (R-s)\,\frac{mE}{1-(1-m)E},\qquad E=e^{-a\Delta},$$

and the unit never reaches its floor exactly when
`m > ((1 - rho)/rho) (exp(a Delta) - 1)`. If its `n` emitting neighbors
fire equally spaced with the period `T_0` of a unit on its sink, the mix
above which it is silent is

$$m_n = \frac{1-\rho}{\rho}\,\Bigl((1-\rho)^{-1/n}-1\Bigr).$$

*Proof.* Between two Receptions the height of the form above the sink is
multiplied by `E`, and a Reception takes a height `h` to
`(1 - m) h + m (R - s)`. The recursion contracts by the factor
`(1 - m) E`, so it converges to the stated value, which is the lowest
height of a cycle. It exceeds the height `(1 - rho)(R - s)` of the floor
exactly under the inequality. With `Delta = T_0 / n`,
`exp(a Delta) = (1 - rho)^{-1/n}`.

`m_1 = 1`: one neighbor never silences a unit, as Proposition 5 says of a
pair. `m_n` falls as `n` grows, like `(1 - rho) ln(1/(1 - rho)) / (rho n)`
for large `n`. At `rho = 1/2` it is 0.414, 0.260, 0.149 and 0.091 for two,
three, five and eight emitters.

**Checked on a star.** With the coupling at two hundredths of the
admissible one and the leaves prepared equally spaced, the hub emitted at
`0.97 m_n` and never at `1.03 m_n`, for `n` of 2, 3, 5 and 8 and `rho` of
0.3, 0.5 and 0.7 in six combinations. A stronger coupling lowers the mix:
at eight tenths of the admissible coupling the hub of three leaves was
silent from about 0.18 at `rho = 1/2`, against `m_3 = 0.26`. No formula is
derived for that dependence.

**Observed on other supports**, at `rho = 1/2` and a mix of 0.5.

- A complete graph of five and a four by four grid kept every unit
  emitting, in three starts each at a weak and a strong coupling.
- Rings of six and eight at a strong coupling ended in some starts with
  one of their two colors silent, and in others with every unit emitting.
  Which color fell silent depended on the start.
- A preferential-attachment graph of thirty units ended with five or six
  silent units. They were its hubs, each with four to nine emitting
  neighbors. Five were silent in all three starts and a sixth in one.
  Six or seven units with two or more emitting neighbors, for which the
  mix exceeds `m_2`, kept emitting: the threshold of a driven unit is not
  sufficient when the emitters are themselves raised.
- After a kick of `0.4 X` to the most active unit, the silent set was
  unchanged in eleven of twelve cases.
- The hub of a star of three leaves, silent at the registered default mix,
  emitted again as often as the two leaves left when it lost one relation.

**Identity.** The candidate identity of a split is its silent set, the
units that never emit, with the emission order of the others. It is
acquired: one support can hold different silent sets from different starts.
It persisted under a kick in the cases above, and it changes when a
relation is lost or when the mix crosses the threshold of a unit. No
general definition is given and no persistence is proved.

<a id="floor-rule-robustness"></a>
## Robustness over ratio, coupling and size

The observations above were first made at `rho = 1/2` on supports of at
most nine units. The [tests](../tests/operators/test_floor_robustness.py)
repeat them on the exact model with the capacity of the set. Coupling is
given as a share of the admissible one at the largest degree.

| Regularity | Range | Outcome |
| --- | --- | --- |
| Alternation of a pair attracts | `rho` of 0.2, 0.35, 0.5, 0.65 and 0.8, shares of 0.1, 0.5 and 0.9 | Held at all fifteen points. The state of Proposition 3 repeats within `1e-9` and the slope of the map lies between 0.71 and 0.998. |
| Complete graphs fire equally spaced | Three to five units, `rho` of 0.3, 0.5 and 0.7, three starts each | Held in every run. Six and eight units reached it within `1e-12` only after runs several times longer. |
| Rings rotate with an integer winding inside the band | Four to eight units, three values of `rho`, four starts each | Held in all sixty runs. Nine, ten and twelve units reached it after longer runs. |
| Larger regular supports share a rhythm | Rings of 30 and 60, random graphs of degree three with 30 and 60 units, a six by six torus | Held. On these supports every related pair fired more than a quarter period apart, and exactly half a period on the torus. The ring of sixty was within one firing in forty when its run ended. |
| Reception gives an irregular support a common rhythm | Two random trees, a random connected graph and two preferential-attachment graphs of 20 to 30 units, mixes of 0.05 to 0.5 | **Failed.** The emission rates spread further apart with Reception than without it, at every mix. Leaves always emitted and the units that stopped had the largest degrees. |
| A common rhythm survives unequal rates | A ring of thirty with rates spread by five percent, one draw | **Failed.** At equal rates the ring shares a rhythm. At that spread at most six units in ten stayed in the largest common rhythm. |

The first failed row limits the [earlier observation](#floor-rule-reception):
a path of three or four and a star of three reach a common rhythm at a
small mix, and larger irregular supports do not. The second limits R2: the
common rhythm of this sweep is one of equal units. A
[later sweep](#floor-rule-unequal-rates) narrows it: with Reception at the
registered mix the same ring shares a rhythm at that spread.

<a id="floor-rule-operator-account"></a>
## The other operators and memory

The set executes two of the thirteen registered operators. This section
accounts for the other eleven and for memory. Each row names what the
registered primitive does, in the elementary maps of the
[classification](OPERATOR_MECHANISMS.md#primitive-classification), and what
that would be in the set. A row is not a result unless it says so.

| Operator | Registered primitive action | In the set |
| --- | --- | --- |
| Emission (AL) | Raises form by a boost. | Integrated: the event at the floor. |
| Reception (EN) | Moves form toward the mean of its sources. | Integrated: the neighbors of an emitter read the emitted form. |
| Resonance (RA) | Moves form toward its neighbors inside the quarter turn of U3, raises capacity and moves phase. | Its form part is an optional event of the research law: a receiver inside the quarter turn takes the emitted form, executed as Reception at a mix of one ([holding](#floor-rule-holding)). The registered stage is not used. Its capacity rise alone has no bound in the set, by Proposition 10. It is a rise of the [exchange of capacity](#floor-rule-capacity-exchange) when the emitter pays for it. Its phase step acts through the [phase](#floor-rule-phase) of the set: alone it would hold a close pair below a derived coupling, and in the registered stage the form part throws back a unit that is about to emit. |
| Coupling (UM) | Moves phases toward a consensus, writes stored pressure and creates a relation under U3. | Not realized. The conductance law creates relations as a flow and starves those inside a quarter turn. With the [holding event](#floor-rule-holding) a relation created under U3 would admit a unit into a group. Its creation of a relation has a role in an exact model and in one executed event: it admits a pair inside a quarter turn in two different components, so the supports it builds are trees ([relations created at emissions](#floor-rule-assembly)). The research law executes the creation through the registered stage, with the stored phase written from form and a declared conductance. Its phase push acts through the [phase](#floor-rule-phase) of the set: it holds close units together below a derived coupling, and the research law executes it. |
| Silence (SHA) | Lowers capacity. | Its lowering is an option of the research law: in the [exchange of capacity](#floor-rule-capacity-exchange) an emitter executes it at the reciprocal of the rise, a derived factor. At its registered factor the common tempo decays. |
| Expansion (VAL), Contraction (NUL) | Dilate form and capacity. Contraction also rescales stored pressure. | The rise of Expansion is an option of the research law: in the [exchange of capacity](#floor-rule-capacity-exchange) a unit related to an emitter executes it with the form part off. Contraction reduces to Silence. Their form part depends on the zero of form and, measured from the sink, is a shift of the rhythm of the unit, by the identity below. No requirement asks for that shift. |
| Coherence (IL), Dissonance (OZ), Transition (NAV) | Write stored pressure. | Nothing to act on: the set keeps no stored pressure and refreshes it at every stage. For the form row each is a capacity changed for one step or a form translation. Reduced, and not needed by R1 to R6 here. The research law executes Coherence after each Expansion of the [exchange of capacity](#floor-rule-capacity-exchange), because the registered grammar requires a stabilizer there. The registered stage of Transition also lowers capacity and moves stored phase, which through the [phase](#floor-rule-phase) of the set is a shift of the rhythm of the unit. The grammar admits Dissonance only after a handler ([executed](#floor-rule-remaining-operators)). Under the floor on pressure the research law executes Coherence and Dissonance as moves of form, in a [cycle](#floor-rule-cycle). |
| Self-organization (THOL) | Writes stored pressure from the form history. Its public path can create a nested node. | The primitive is reduced as the row above. The nested node is left outside. The stage creates an isolated child below one unit, at every emission once a history of form is supplied, and nothing of a group enters it. Related to its parent by the registered Coupling of a birth, the child is a record of the mean form of that parent. A [held group](#floor-rule-holding) is a unit of a next level by the law of the set itself ([levels](#floor-rule-levels)). |
| Mutation (ZHIR) | Translates phase, admitted by a growth of form in its history. | Not integrated. A translation of the phase of a unit is, in the set, the shift of rhythm of the identity below. Left outside: its gate opens on a rise of form, which in the set is an event of the unit ([history of form](#floor-rule-history-of-form)). The stored phase that it moves is carried by the [phase](#floor-rule-phase) of the set, where its move is that shift of rhythm, and no requirement asks for one. |
| Recursivity (REMESH) | The primitive is an advisory. The network action mixes form with its own past value. | Left outside. It is the registered memory of form: its network action mixes a form with two of its own past values. A history sampled by the angle of a unit hides every kick from it. With a clock matched to the period it leaves a unit alone four ninths of a kick, it slows the return of a pair and, unmatched, it unsettles a rhythm ([Propositions 15 and 16](#floor-rule-history-of-form)). The memory of the set is in its conductances and its acquired rates. |

**Memory.** The set remembers in two ways and lacks a third.

- Under the conductance law the conductances are a slow record of past
  form differences, over a time of the order of the inverse rate.
- The winding of a ring and the silent set of a split are acquired: they
  depend on the start and persist.
- No form reads its own past. The echo that Recursivity provides and the
  histories that gate Mutation and Self-organization have no counterpart.
  A nested node related to its parent would hold the mean of that past
  ([levels](#floor-rule-levels)), and no requirement asks for it.

**Corollary of Proposition 5 (full Reception).** At a mix of one the
receiver takes the emitted form. A pair then has equal forms after its
first event and emits together from then on. On a path this does not
follow: an inner unit joined to two unequal neighbors keeps a form of its
own. A [test](../tests/operators/test_floor_reception.py) checks both.

**Proposition 7 (groups as units).** Split the units into groups such that
the units of a group share their intrinsic rate, floor and sink conductance,
and every unit of a group has the same total conductance to each other
group. If the forms are equal inside every group at one time, they stay
equal, and the group forms obey the same law on the support of groups,
where the conductance between two groups is that total.

*Proof.* A relation inside a group joins equal forms and carries no flow.
Every unit of a group then has the same rate of change, so the forms stay
equal between events. They reach their floor together and emit in one
stage, and they receive from the same emitters by the same mean. What
remains of the flow of a unit is its sink and its totals to the other
groups.

A [test](../tests/operators/test_floor_emission_graphs.py) runs two groups
of two in a complete graph of four as one pair with twice the coupling. The
proposition says nothing of a group whose forms are only close. The
[holding event](#floor-rule-holding) makes the forms of a group equal at
each emission of its leader, and
[Proposition 19](#floor-rule-levels) bounds what they do in between.

**Identity (a dilation about the sink is a shift of rhythm).** A unit on
its sink has `x(t) - s = (x(0) - s) exp(-a t)`. Multiplying its height
above the sink by `lambda` gives the form it has a time `ln(1/lambda) / a`
later. Measured from the sink, the form part of Contraction and of
Expansion and a translation of the rhythm of an uncoupled unit are
therefore one map. The registered dilations act about the zero of form,
which the offset freedom of the set may place at the sink.

**What this leaves open.** The set holds emissions apart. Whether an event
of the registered operators holds close units together decided three rows
at once: Resonance, Coupling under U3 and the nested node. The
[next section](#floor-rule-holding) answers it. The
[exchange of capacity](#floor-rule-capacity-exchange) gives a role to
Silence and to the rise of Expansion. The rows of Mutation, of the form
part of the two dilations and of Recursivity stay as stated: no
requirement asks for a shift of rhythm or a memory of form.

<a id="floor-rule-holding"></a>
## An event that holds close units together

The [account](#floor-rule-operator-account) left open whether an event of
the registered operators holds close units together. This section states
one such event, proves what it does to a pair and records what it does on
supports. The [tests](../tests/operators/test_floor_holding.py) use the
exact model.

**The angle of a unit.** A unit alone on its sink falls from `R` to its
floor in the time `T_0 = ln(1/(1 - rho)) / a`. Its angle at the form `x` is
the share of that fall it has covered,

$$\varphi(x)=\frac{\ln\bigl((R-s)/(x-s)\bigr)}{\ln\bigl(1/(1-\rho)\bigr)} .$$

A unit that just rose stands at angle zero. A unit at its floor stands at
one, which is the same point of the turn. The angle is read from form and
is no coordinate of its own.

**The event.** After an Emission stage, a unit that has a relation with an
emitter and did not emit compares its angle with that of the emitter,
which is zero. Inside the window `min(phi, 1 - phi) <= w` it takes the
emitted form: Reception at a mix of one, with the emitters as its sources.
Outside the window it executes Reception at the mix of the set, or nothing
where the set has none. The window is the bound of U3, `w = 1/4` of a
turn. The Emission opens the decision, the unit reads its own form, and
the stage is the Reception that the set already has.

In heights above the floor the window is two bands. Write `h = R - s`. A
unit at the height `d` above its floor is inside when
`d <= d_lo = h ((1 - rho)^(3/4) - (1 - rho))`, close to its own emission,
or when `d >= d_hi = h ((1 - rho)^(1/4) - (1 - rho))`, soon after one. At
`rho = 1/2` these are 0.189 and 0.682 of the boost.

### A pair with the window

**Proposition 8 (a pair with the window).** Take two equal units and let
`d` be the height of one above its floor when the other emits.

1. If `d` lies inside the window, the two forms are equal after the event
   and the pair emits together at every later event.
2. If it lies outside, the event is that of
   [Proposition 5](#floor-rule-reception) with `u = (1 - m)(X - d)`, and the
   next height is `u E(u)`.
3. The alternating state persists if and only if its height
   `d* = X - u*/(1 - m)` lies strictly between `d_lo` and `d_hi`, where
   `u*` is its difference after an event.
4. When a start is the angle of one unit at the first emission of the
   other, taken uniformly over the turn, at least half of the starts end
   together.

*Proof.* In the first case both units stand at `R` after the Reception at
a mix of one. Equal units with equal forms have equal rates of change,
because the relation between them carries no flow. They reach the floor
together, emit in one stage and stand at `R` again. The second case is
the definition of the event. The alternating state is a fixed point of
the map of the second case, so it persists exactly when it never enters
the window. The window covers the angles up to a quarter and from three
quarters, which is half of the turn.

Without Reception the alternating state lies outside the window at the
fifteen points of the [sweep](#floor-rule-robustness), with `d*` between
0.22 and 0.46 of the boost. The pair then has two states, the alternation
and emitting together. At `rho = 1/2` and `q = 1/2`, 65 percent of the
starts end together. With Reception the alternating receiver stands
lower. At the registered mix, `rho = 1/2` and `q = 0.9` it is inside the
window and every start ends together.

**Proposition 9 (a slower unit follows).** Let two units start together at
`R` without coupling, the second with `1 - delta` times the rate of the
first. The first emits alone, when the second stands at the angle
`1 - delta`. The second takes the form if and only if `delta <= w`. The
state then repeats: the pair has the period of its faster unit and the
slower unit never emits.

*Proof.* The heights above the sink are `h exp(-a t)` and
`h exp(-(1 - delta) a t)`. The first reaches its floor at `T_0`, when the
angle of the second is `(1 - delta) a T_0 / ln(1/(1 - rho)) = 1 - delta`.
Inside the window it takes the form `R` and the start recurs.

In the set the quarter turn of U3 is therefore a tolerance of a quarter in
rate. A coupling widens it: at `rho = 1/2` the largest slowdown held was
0.26, 0.32 and 0.38 at `q` of 0.1, 0.5 and 0.9. Started apart, a pair with
a slowdown of 0.03 at `q = 0.1` and one of 0.1 at `q = 0.5`, both beyond
the range in which the alternation locks, ended held from each of twelve
starts.

### Supports

A unit takes the form of emitters it is related to, and a unit that took a
form does not emit at that event. A group therefore reaches no further
than the neighbors of its emitter. These are finite observations at
`rho = 1/2`, with the coupling at 0.8 of the admissible one unless stated.

| Support | Case | Outcome |
| --- | --- | --- |
| Complete, three to six equal units | No Reception, four starts each | One group or two. The forms inside a group are equal, so [Proposition 7](#floor-rule-operator-account) applies and two groups alternate as a pair. |
| Complete, equally spaced starts | Coupling at 0.3 of the admissible one | Three units stay apart. Four merge into two pairs. |
| Complete, eight units with rates spread by five percent | One draw, two starts | Without the window, no common rhythm. With it, one group led by the fastest unit, or two groups, each led by its fastest unit. Every other unit takes the form at each emission of its leader and never emits. |
| Ring of six | Reception at the registered mix, three starts | Three alternate units emit and each holds one neighbor. All six are reset at one rate. |
| Ring of thirty with rates spread by five percent | Reception at the registered mix, one draw, one start | **Lost.** Without the window all thirty share a rhythm, which the same ring without Reception does not. With the window at most three units in ten are reset at a common rate. |
| Random graph of degree three, twenty equal units | No Reception, one start | **Lost.** Without the window all twenty share a rhythm. With it at most three in ten are reset at a common rate. |

Where the coupling is weak the angle is the time since the last emission
over the period, and groups that stay more than a quarter turn apart
number at most three.

On a complete support the neighbors of an emitter are all the units, and
the event gives unequal units a common rhythm that the flow alone does not
give them. On a sparse support a unit that takes the form of one neighbor
is displaced against its other neighbors, and the common rhythm of the
flow is lost. The row of the ring of thirty also narrows an
[earlier failure](#floor-rule-robustness): Reception at the registered mix
restores the common rhythm of that ring at that spread.

**A group.** A group is an emitter and the related units that take its
form at each of its emissions. It is acquired: which units lead depends on
the start and, among unequal units, on the rates. It persists under a
kick: in a complete support of four that emits as one group, a unit
lowered by 0.1 to 0.9 of the boost was taken back within three events,
after which the four forms were equal again.

**The conductance law inside a group.** Equal forms carry no difference,
so the [law](#floor-rule-conductance-law) gives `dk/dt = -epsilon k` and the
relation of a held pair of equal units decays without reaching zero. For
a follower slower by `delta` the conductance rests at the gain times the
mean form difference of the cycle,

$$k^{*}\approx\alpha\,\frac{h}{T}\left(\frac{1-(1-\rho)^{1-\delta}}{1-\delta}-\rho\right),\qquad T=\ln\frac{1}{1-\rho},$$

which the numerical model meets within one percent at `delta` of 0.05 and
0.15. A group needs no conductance to hold: Proposition 9 is the case of
none. The law keeps conductance between groups, whose forms differ, and
starves it inside them. This is the [earlier observation](#floor-rule-conductance-law)
that the relations it keeps lie outside the quarter turn.

### The event in the engine

`run_floor_emission` takes the window as `holding`. It executes the event
as the registered Reception at a mix of one on the units inside the
window, with the emitters as explicit sources, and configures that mix for
those stages alone. The angle is read against the rest form of each unit,
the conductance-weighted mean form of its held neighbors. The
[tests](../tests/operators/test_floor_holding_engine.py) compare six runs
with the exact model, on a pair, a pair of unequal units, a complete
support of four, a star and a ring of six, and one run under the
conductance law with the numerical model.

### The registered Resonance stage

The same tests execute the registered Resonance (RA) stage on the
receiver of a pair after an Emission.

- With the zero of form between the sink and the raised form, its identity
  gate rejects the stage, because the form would change sign. The set is
  unchanged by a common offset, so forms can be measured from the sink.
- Its gate reads the stored phase. With that phase written from the angle
  of the form, the gate is the window. The stage averages every neighbor
  inside the gate and not the emitters alone. A sink enters the mean
  unless its stored phase is kept apart, and a sink has no rhythm to give
  it one.
- At its registered factor, `1/(2 pi)`, the form moves by that share of the
  gap, which holds no pair by Proposition 5. At a factor of one, which its
  contract admits, the receiver takes the emitted form.
- The stage also multiplies the capacity by `1 + 1/(8 pi)` and moves the
  stored phase by `1/(4 pi)` of its gap. Its contract requires a positive
  capacity factor, so the rise cannot be set to zero.
- From a capacity inside the configured
  [capacity rails](../docs/contracts/OPERATOR_EVENTS.md#capacity-rails-at-the-write-boundary)
  the stage stops at the ceiling `VF_MAX`, as the general runtime does
  after each step. That ceiling is a number in the configured time unit.
  The set declares none: a common scaling of its rates is a change of
  clock, by [Proposition 13](#floor-rule-capacity-exchange).

**Proposition 10 (the capacity rise has no bound in the set).** Let a held
pair without coupling multiply by `g`, with `1 < g < 4/3`, the rate of the
unit that takes the form. Then the times of its events converge to a
finite time.

*Proof.* From a joint start the faster unit emits and the slower one takes
the form, so each event multiplies the smaller rate by `g`. Over two
successive events the smaller rate grows at least by `g`. Once the roles
have alternated the two rates differ by less than the factor `g`, inside
the tolerance of Proposition 9, so the pair stays held. The time between
two events is the fall of the faster unit, which is inversely proportional
to its rate. These times are bounded by a geometric sequence of ratio
`g^(-1/2)`, whose sum is finite.

For the registered factor a test follows 120 events: each interval is
shorter than the one two events before by that factor. Under the
configured ceiling of the engine the two rates end at that ceiling
instead, and the rhythm of a held pair is then a configured number and
no property of its units.

So the registered stage does not realize the event in the set, and its
form part does. Under the delegation of this line the event is executed as
Reception at a mix of one inside the window. The capacity rise of
Resonance is left outside, with Proposition 10 as its reason. Its phase
step acts through the [phase of the set](#floor-rule-phase), where the
form part of the same stage works against it.

**Coupling under U3.** Two free equal units keep the difference of their
angles between events. Two units inside a quarter turn of each other are
therefore the two of which one takes the form at the next emission of the
other, once they are related. In the set a relation created under U3
admits a unit into the group of the other. No event of the set creates a
relation: what would open that decision, and with which conductance, is
open.

**What this decides.** The event exists and it is not part of the set by
default. The research law offers it as an option, because on sparse
supports it removes the common rhythm that R2 asks for and on complete
supports it gives that rhythm to unequal units. It adds no primitive: it
is Reception with a mix of one inside the quarter turn. Which of the two
a system of coupled units shows is a question for a comparison with data:
a pair of equal units that only alternates, or one that also stays
together when it starts close.

<a id="floor-rule-unequal-rates"></a>
## Units with unequal rates

Measured units are never equal. This section asks how far apart the
intrinsic rates can lie before a common rhythm is lost, for the three ways
the set has of sharing one: the flow of a relation, Reception of the
emitted form and the [holding event](#floor-rule-holding). The first two
keep a pair in alternation and the third keeps it together. The
[tests](../tests/operators/test_floor_unequal_rates.py) use the exact
model.

Throughout, the second unit has `1 - delta` times the rate of the first.
Heights are measured from the sink over the raised height, so the floor
stands at `c = 1 - rho`, and `T = ln(1/c)`.

### A pair of unequal units

**Proposition 11 (Reception without flow).** Let two units share no flow
and execute Reception at the mix `m` at each emission of the other. Write
`A = (1 - m) c + m` and let `s*` be the solution in `(0, 1)` of

$$(1-m)\left(\frac{c}{A}\right)^{s}+m=c^{\,1-s}.$$

For `delta < delta_m = 1 - s*` the pair has an alternating state. It
attracts unless its crossing is tangent. At `delta_m` it is the state in
which the two units emit together.

*Proof.* Let `z` be the height of the slower unit when the faster one
emits, and `s = 1 - delta`. After its Reception the slower unit stands at
`y = (1 - m) z + m`. It reaches the floor first when `y < c^(1-s)`. The
faster unit then stands at `(c/y)^(1/s)` and, after its own Reception, at
`w = (1 - m)(c/y)^(1/s) + m`. When the faster unit reaches its floor the
slower one stands at `z' = (c/w)^s`. This map from `z` to `z'` increases,
and `z' > c` because `w < 1`. At the end of its domain, where
`y = c^(1-s)`, it gives `w = A` and `z' = (c/A)^s`. That value lies below
the end of the domain exactly when the left side of the equation is
smaller than the right. As `s` falls from one, the left side rises and the
right side falls, so this holds from `s = 1` down to the single solution
`s*`. The map then crosses the diagonal from above, with a slope of at
most one. At `s*` the crossing is the end of the domain, where the faster
unit reaches its floor as the slower one emits.

The exact model finds no alternating state beyond `delta_m`: a unit then
emits twice in a row. At `rho = 1/2` the range is 0.063 at a mix of 0.05,
0.110 at 0.1 and 0.188 at the registered mix. At that mix it is 0.165 at
`rho = 0.2` and 0.229 at `rho = 0.8`.

**Proposition 12 (a weak flow without Reception).** To first order in the
coupling `q`, the alternating state of a pair exists for
`delta < F(rho) q`, with

$$F(\rho)=\max_{0<\psi<1/2}\bigl[f(\psi)-f(1-\psi)\bigr],\qquad f(D)=(1-D)\,e^{-DT}+D\,e^{(1-D)T}.$$

*Derivation.* Let `theta` be the angle of a unit, so that its height is
`exp(-theta T)`. The flow of the relation changes the rate of the angle of
unit `i` by `-(r_i q / T)(exp((theta_i - theta_j) T) - 1)`. Averaged over a
turn at a fixed lag `D` of the other unit, this is
`-(r_i q / T)(f(D) - 1)`. To first order in `q` and `delta`, the lag `psi`
of the slower unit then obeys
`T dpsi/dt = -delta + q (f(psi) - f(1 - psi))`. It has a fixed point while
`delta` stays below the largest value of the bracket, and the fixed point
on the side of `psi = 1/2` attracts.

`F` is 0.00036 at `rho = 0.2`, 0.0109 at `rho = 1/2` and 0.146 at
`rho = 0.8`, and its maximum lies at a lag near 0.21. The return map of
the exact model gives ranges of 1.03 and 1.01 times `F q` at the weakest
couplings computed, `q = 0.01` at `rho = 1/2` and `q = 0.0025` at
`rho = 0.8`. At stronger couplings the range grows faster than `q`: at
`rho = 1/2` it is 0.0053, 0.018 and 0.063 at `q` of 0.25, 0.5 and 0.9. It
ends where the attracting state meets a repelling one.

At `rho = 1/2` the three ranges of a pair stand far apart.

| What the two units share | `q` near zero | `q = 0.5` | `q = 0.9` |
| --- | --- | --- | --- |
| The flow of their relation | `0.011 q` | 0.018 | 0.063 |
| Reception at the registered mix | 0.188 | 0.223 | 0.246 |
| The holding event | 0.250 | 0.32 | 0.38 |

The first two rows are alternation and the third is emitting together.
Two phase oscillators coupled through the sine of their difference lock
while their relative difference of rates stays below twice their coupling
over their rate. The flow of the set is such a coupling of relative
strength `F(rho) q`, about one percent of `q` at `rho = 1/2`. The two events
are no weak couplings: each moves a form by a finite amount at once.

### Supports of unequal units

The table gives the share of units in the largest common rhythm late in a
run. A unit is counted by its resets, each an emission or a taking of
form, and units share a rhythm when their counts differ by at most one.
Each value is the mean of three draws of rates, uniform within the spread,
with one start, the coupling at 0.8 of the admissible one and `rho = 1/2`.

| Support | What the units share | 1 % | 2 % | 5 % | 10 % | 20 % |
| --- | --- | --- | --- | --- | --- | --- |
| Ring of thirty | Flow alone | 0.94 | 0.77 | 0.38 | 0.24 | 0.16 |
| | Reception | 1.00 | 1.00 | 1.00 | 0.64 | 0.23 |
| | Holding | 0.62 | 0.38 | 0.14 | 0.14 | 0.13 |
| Random graph of degree three, thirty units | Flow alone | 0.92 | 0.70 | 0.42 | 0.23 | 0.17 |
| | Reception | 1.00 | 1.00 | 1.00 | 0.80 | 0.14 |
| | Holding | 0.16 | 0.13 | 0.13 | 0.10 | 0.09 |
| Complete, twelve units | Flow alone | 0.81 | 0.72 | 0.44 | 0.33 | 0.22 |
| | Reception | 0.44 | 0.39 | 0.42 | 0.50 | 0.53 |
| | Holding | 1.00 | 1.00 | 0.89 | 1.00 | 0.78 |
| | Holding with Reception | 1.00 | 1.00 | 1.00 | 1.00 | 0.86 |

With two more starts per draw, Reception kept every unit of the ring and
of the random graph in one rhythm at five percent in all nine runs each.
Holding with Reception did so on the complete support at five and at ten
percent. At ten percent Reception kept the ring whole in none of nine runs
and the random graph in six. On the two sparse supports holding with
Reception gave the values of holding alone. The sweep ran outside the
tests, which hold one draw on each support at five percent.

On the complete support Reception alone leaves between one and seven of
the twelve units silent. This agrees with
[Proposition 6](#floor-rule-roles): the
registered mix lies above the mix that silences a unit driven by eleven
emitters, which is 0.065 at `rho = 1/2`.

### What a comparison may assume

- **Sparse supports**, such as a ring or a random graph of degree three:
  Reception at the registered mix, with rates within five percent. The
  flow alone loses units from one percent on, and the holding event
  removes the common rhythm.
- **Complete supports:** the holding event with Reception, with rates
  within ten percent. Reception alone silences units, and the flow alone
  loses units from one percent on.
- **A pair:** any of the three, inside its range of the table above.

No one composition of the set carried unequal units on both kinds of
support. The composition therefore belongs to the declared preparation of
a comparison, together with its support.

<a id="floor-rule-capacity-exchange"></a>
## An exchange of capacity

Four registered operators change capacity. Silence (SHA) and Contraction
(NUL) lower it, and Resonance (RA) and Expansion (VAL) raise it. In the set
a capacity is the rate of the rhythm of a unit. This section asks whether
events built from those steps bring unequal rates together and stay
bounded. The [tests](../tests/operators/test_floor_capacity_exchange.py)
use the exact model.

**Proposition 13 (a scaling of the rates is a change of clock).** Multiply
every intrinsic rate by `lambda`. Every form orbit is kept and every time is
divided by `lambda`.

*Proof.* The flow is `dx_i/dt = r_i sum_j k_ij (x_j - x_i)`. If `x(t)` solves
it, `x(lambda t)` solves it with the rates `lambda r_i`. Emission reads a
form at its floor and Reception maps forms, so both commute with the change
of clock.

Nothing in the set reads the common scale of the rates. A rule that changes
capacity at events and reads forms therefore cannot restore that scale. The
forms and the ratios of the rates evolve on their own, and the common scale
is multiplied by the steps that the rule applies, so it stays bounded only
if those steps cancel. The conductance law has a rate of its own and lies
outside this statement.

**The exchange.** At each emission, every unit related to the emitter that
did not emit multiplies its rate by `g > 1`, and the emitter divides its own
by `g` once for each such unit. Units that emit together exchange nothing.

**Proposition 14 (the exchange).** Let `N_i` count the emissions of unit
`i`.

1. The product of all rates is constant.
2. `ln r_i(t) = ln r_i(0) + ln g * sum_j (N_j(t) - N_i(t))`, summed over the
   relations of `i`.
3. The rates stay bounded exactly when the emission counts of related
   units stay within a bounded difference. On a connected support every
   unit then has the same mean emission rate.
4. For two units that share nothing else, write
   `m = ln(r_1(0)/r_2(0)) / (2 ln g)`. From a finite time on,
   `m - 2 < N_1 - N_2 < m + 2`, and the two rates stay within `g^4` of each
   other.

*Proof.* Each exchange multiplies one rate by `g` and another by `1/g`,
which gives the first statement. A unit rises once for each emission of a
related unit that it does not share and lowers once for each of its own
that the other does not share. The shared ones cancel in the difference,
which gives the second. The sum in it is a Laplacian of the counts, and on
a connected support a bounded Laplacian bounds the differences of the
counts, which gives the third. For the fourth, the ratio of the two rates
is `g^(2(m - D))` with `D = N_1 - N_2`. While the first unit is the faster,
its angle advances at least as much as that of the second, so `D` falls by
at most one over such an interval, and it rises by at most one while the
first unit is the slower. `D` cannot stay below `m - 1` for ever, because
the first unit is then faster by at least `g^2` and gains emissions without
end. So `D` comes within one of `m` and afterwards leaves the interval from
`m - 2` to `m + 2` at neither end.

A free pair with rates in the ratio of ten to one ended within one count of
`m`, with the product of its rates kept to rounding. With Reception at the
registered mix, pairs in the ratios of two and five ended locked in
alternation.

### The registered steps

[Tests](../tests/operators/test_floor_capacity_exchange_engine.py) execute
the registered stages on a unit of the set.

- **Silence** multiplies the capacity by its factor, registered as
  `1 - 1/(4 pi)`, and changes nothing else.
- **Expansion** multiplies the capacity by `1 + 1/(4 pi)`. It also
  multiplies the form by that factor about the zero of form, unless the
  flag `EDGE_AWARE_ENABLED` is off. That form part depends on where the
  zero of form lies, which the set leaves free.
- **Contraction** lowers the capacity by the step of Silence and has the
  same form part in the other direction. It also rescales stored pressure,
  which the set refreshes.
- The registered grammar counts each Expansion as a destabilizer. It
  rejects a third one on a unit unless a stabilizer came between, and
  Coherence (IL) is one. In the set Coherence changes nothing that the
  flow reads.

The registered rise and the registered lowering do not cancel:
`(1 + 1/(4 pi))(1 - 1/(4 pi)) = 1 - 1/(16 pi^2)`. By Proposition 13 an
exchange built from them multiplies the product of two rates by 0.9937
each time. A pair then keeps its counts equal while its common tempo
decays, to half after about 110 of its cycles. The exchange stays bounded
with one derived factor: Silence at the reciprocal of the rise, 0.926,
which its contract admits. With the rise of Resonance, `1 + 1/(8 pi)`, the
reciprocal is 0.962, and [Proposition 10](#floor-rule-holding) no longer
applies: the emitter pays for the rise of the unit that takes its form.

### The exchange in the engine

`run_floor_emission` takes the rise as `exchange`. After the Emission and
Reception stages of an event, each unit related to an emitter executes the
registered Expansion with the form part off, once for each such emitter,
and then the registered Coherence. Each emitter executes the registered
Silence at the reciprocal factor, once for each such unit. The law
configures those factors and that flag for those stages alone. Five runs
agree with the exact model in forms and capacities, on a pair, a pair of
unequal units with Reception, a complete support of four, a star and a
held pair, and the product of the capacities is kept to rounding. With
this option the law executes five registered operators: Emission,
Reception, Expansion, Coherence and Silence.

### Supports under the exchange

These are finite observations at `rho = 1/2`, with the coupling at 0.8 of
the admissible one and the registered rise of Expansion. A common rhythm
means emission counts within one of each other late in a run.

| Support | Case | Without the exchange | With it |
| --- | --- | --- | --- |
| Path of six and random tree of twenty, equal units | Flow alone | At most seven units in ten share a rhythm | All |
| Star of eight, equal units | Reception at the registered mix | The hub never emits | All emit equally often, and the rate of the hub has risen |
| Ring of twelve, rates spread by fifty percent | Flow alone, one draw | Fewer than two in ten | All |
| Random graph of degree three, thirty units, same spread | Flow alone, one draw | Fewer than two in ten | All |
| Complete, twelve units, same spread | Reception, one draw | At most seven in ten, with silent units | All |

Outside the tests, a ring of thirty at spreads of ten and twenty percent
shared a rhythm in three of four runs after two thousand events per unit,
and the complete and the random support kept theirs in a second draw.

The exchange is a feedback on counts. By the identity of Proposition 14 a
unit that emits less often than its relations speeds up until it does not.
In a common rhythm every unit rises and lowers equally often within a
cycle. Its rate then returns to the same value each cycle, and the order
of emission carries the differences of the rates.

**What it removes.** A unit cannot stay silent beside units that keep
emitting, because its rate would rise without end. The split into emitters
and receivers of the [roles](#floor-rule-roles) does not survive the
exchange, and the silent set is no identity under it. What is acquired
instead is the set of rates. The exchange also combined poorly with the
[holding event](#floor-rule-holding): outside the tests, on the complete
support of twelve the units of a group took turns leading and their
resets were no longer common.

**What this decides.** Under the delegation of this line the exchange is a
third option of the research law, beside Reception and the holding event.
Silence and Expansion each have a role in it with one of their parts: the
lowering at a derived factor and the rise with the form part off.
Contraction reduces to Silence, since its other parts are a shift of
rhythm and a write of stored pressure. Coherence takes part because the
registered grammar asks for it, and it has no effect in the set. With
Reception and the exchange, one composition carried every support tried,
sparse, complete and irregular, up to a spread of rates of fifty percent.

<a id="floor-rule-remaining-operators"></a>
## The operators that the set does not use

The owner decided on 2026-12-03 that the integration of the operators, of
memory and of what the paradigm holds as fundamental comes before any
comparison with data. This section executes the registered stage of each
operator that has no role yet on a unit of the set, under live grammar, and
records what it does or why it is refused. Forms are measured from the sink
and the stored phase of a unit is written from the angle of its form. The
[tests](../tests/operators/test_floor_remaining_operators.py) hold every
row.

| Operator | What its registered stage did | What it would need in the set |
| --- | --- | --- |
| Dissonance (OZ) | Refused by the grammar: a bifurcation trigger needs a handler, Coherence or Self-organization, in its recent context. | That context, and a pressure that is read: the set refreshes the one it writes. The [cycle](#floor-rule-cycle) supplies both. |
| Transition (NAV) | Admitted. It lowered the capacity by five percent, advanced the stored phase by 0.15 radians and left the form. | A partner step for its lowering, as Silence has in the exchange. Its change depends on a regime that the stage detects. |
| Mutation (ZHIR) | Refused: its gate needs two samples of the history of form. | A history of form kept by the law, and the context that its grammar rule asks for. |
| Coupling (UM) on a relation | Admitted. It moved the stored phase and the capacity of the unit toward the neighbors inside its gate. With the related unit outside the gate and the sink inside, it read the sink. | A phase for the sink, which has no rhythm. |
| Coupling (UM) between two unrelated units | Admitted for two units inside a quarter turn of each other, each with its sink inside its gate: it created the relation and gave it a conductance from the two phases. Refused for two units half a turn apart, and refused when a sink lay outside the gate of its unit. | An occurrence rule: which unit proposes which partner, and when. |
| Self-organization (THOL) | Refused by the grammar: it needs a destabilizer among the last operators of the unit. | That context, and a rule for when a unit nests. With the context and a supplied history it nests an isolated child ([levels](#floor-rule-levels)). |
| Recursivity (REMESH) | Its stage is an advisory and changed nothing. Its network action did not act: it needs nine samples of the history of form. | A history of form kept by the law. |

**The grammar of a cycle.** The registered grammar asks a closure of every
word. A word of Emissions alone, which is what a unit of the bare set
executes, is open under that rule, and Emission followed by Silence is
closed. With the [exchange of capacity](#floor-rule-capacity-exchange) a
unit executes Emission and Silence at its own emission, and Reception,
Expansion and Coherence at each emission of a relation. Its cycle then
ends with a closure and each Expansion has its stabilizer. Three of the
registered rules act on the set as it stands: the closure of U1, the
stabilizer of U2 and the quarter turn of U3 in the
[holding event](#floor-rule-holding). The refusals of Dissonance and of
Self-organization are the context rules of U4.

**Proposition 15 (the echo of Recursivity).** The network action replaces a
form `x` by `(1 - alpha)^2 x + alpha (1 - alpha) x_l + alpha x_g`, where
`x_l` and `x_g` are the forms of the same unit a local and a global delay
before.

1. On a rhythm whose period divides both delays it changes nothing.
2. A displacement `delta` from such a rhythm, later than both samples,
   becomes `(1 - alpha)^2 delta`.
3. For a unit that has not emitted within the delays `d_l` and `d_g`, it
   multiplies the height above the sink by
   `(1 - alpha)^2 + alpha (1 - alpha) exp(a d_l) + alpha exp(a d_g)`, which
   is a shift of rhythm.

*Proof.* The three coefficients add up to one. On a rhythm whose period
divides both delays the two samples equal the present form, and a later
displacement enters the present form alone. Without an emission between,
the height a time `d` before was `exp(a d)` times the present one.

The registered action was executed on a unit alone on its sink, with a
history of four samples a period. It kept the form, and it cut a
displacement of 0.08 to 0.02 at the registered `alpha = 1/2`. With delays
of a quarter and a half of the fall it multiplied the height by 1.254.

The registered memory of form therefore does something that nothing else
in the set does. A unit alone has no force that returns it to its rhythm
after a kick, and the echo is one. It works when the samples of the
history match the period. A unit that reads only its own form has no
clock but that form: sampled at fixed angles, its history holds the same
forms whatever happened to it, and the echo sees no kick. The echo needs
a clock beside the form, as the step of the general runtime is for the
registered history. Which sampling a unit can make with the clock of the
law, and what remains of a kick once the history holds displaced forms,
are open.

<a id="floor-rule-history-of-form"></a>
### The history of form

Mutation and Recursivity read the history of the form of a unit. The
[tests](../tests/operators/test_floor_history_of_form.py) give them one.

**Proposition 16 (what a history can remember).**

1. A history that a unit samples by its own angle, or at its own
   emissions, holds the same forms whatever happened to the unit. An echo
   applied at such a sample changes nothing.
2. Let a clock sample a unit alone four times a period, and let a kick
   displace its rhythm. With one echo a period the displacement settles at
   `1 / (1 + 3 alpha - alpha^2)` of its size, four ninths at the registered
   `alpha = 1/2`. With an echo at every sample it settles at a sixth.

*Proof.* The angle of a unit is a function of its form, so the form at a
given angle is one number, and so is the form after an emission. For the
second statement, measure a displacement by the ratio of the displaced
height above the sink to the undisplaced one at the same reading of the
clock, less one. A free fall keeps that ratio, and the echo acts on it
linearly with weights that add up to one. With one echo a period, write
`p_n` for the displacement before the echo of period `n`, which is also
the sample of that period. Then
`p_(n+1) = a p_n + b p_(n-1) + c p_(n-2)` with `a = (1 - alpha)^2`,
`b = alpha (1 - alpha)` and `c = alpha`. The quantity
`p_n + (1 - a) p_(n-1) + c p_(n-2)` is kept, which gives the limit. With an
echo at every sample the two delays are four and eight steps of the same
recurrence, and the kept quantity gives `1 / (1 + 4 (1 - a) + 4 c)`.

A kick never disappears: a shift of the whole history is invisible to the
echo. The exact model gave 0.44 and 0.45 for kicks of both signs with one
echo a period, and 0.16 and 0.17 with an echo at every sample.

Three finite observations complete the picture.

- With a clock that does not match its period a unit alone loses its
  regular rhythm. At intervals of 0.9, 1.1 and 1.25 of the matched one its
  periods spread by more than a tenth of the fall.
- On a pair with Reception the echo slows the return of the lag after a
  kick. Eight cycles later the lag lay more than ten times further from
  its rest with one echo a period than without it.
- Outside the tests, a ring of twelve with rates spread by twenty percent
  gained no common rhythm from an echo on a common clock.

**Mutation.** With a timestamped history that holds a rise of form, and
with a handler and a destabilizer in its recent context, Mutation is
admitted on a unit. It then moves the stored phase and nothing else. The
Coherence and the Expansion of the
[exchange of capacity](#floor-rule-capacity-exchange) supply that context.
While the form falls it is refused. In the set a form rises only at an
event, so the gate of Mutation opens exactly at the events of a unit, and
what it moves is read by no rule of the set.

**What this decides.** Neither operator enters the set, and the research
law keeps no history of form. The echo of Recursivity remembers a rhythm
only for a unit alone whose clock matches its period, and then in part. It
slows the return of a pair and unsettles a rhythm that its clock does not
match. Mutation acts on a coordinate that the set does not have. The
memory of the set stays in its slow variables: the conductances of the
[conductance law](#floor-rule-conductance-law) and the rates acquired
under the [exchange of capacity](#floor-rule-capacity-exchange).

### The fundamentals of the paradigm in the set

| Fundamental | In the set |
| --- | --- |
| Nodal equation | Kept. The flow is the capacity times a pressure computed from forms. |
| Form | Kept. |
| Capacity | Kept. It is the rate of a rhythm, and the exchange moves it. |
| Phase | The angle of the form of a unit, with a row of its own that follows from the form row ([phase](#floor-rule-phase)). The capacity gives its free rate and the relations its coupling. The research law carries it as the stored phase, the rules of U3 read it, and an operator that moves it moves the form. |
| Pressure | Computed from forms at every evaluation and never stored. The operators that write it are reduced. |
| Support | Kept, with conductances that a law can move. A declared medium says which pairs can relate, and emissions can create the relations as trees. |
| Thirteen operators | Seven execute in the research laws. Coupling has two roles: it creates relations and its phase push holds close units together. Dissonance executes in the [cycle](#floor-rule-cycle), an option that is not adopted. Resonance is realized through Reception and Contraction reduces to Silence. Transition is reduced as a writer of pressure. Mutation, Recursivity and Self-organization are left outside with their reasons. Through the [phase](#floor-rule-phase), the phase steps of Transition and Mutation are shifts of rhythm. |
| Grammar | Live at every stage. U1, U2 and U3 act on the set and U4 appears as refusals. The policy of U6 is met at every event read. The sequence rule of U5 reads a depth of Recursivity, which the set does not use, and its chain rule is the law of a [group](#floor-rule-levels). |
| History of form | Not kept. Given one, the echo of Recursivity is a partial memory for a unit alone and Mutation moves only the stored phase. The memory of the set is in its conductances and its acquired rates. |
| Nested structure | A held group is a unit of the same law, exactly when balanced and within a derived bound otherwise. The registered nested node is not that unit ([levels](#floor-rule-levels)). |
| Tetrad | Read on the support of units ([tetrad](#floor-rule-tetrad)). The phase gradient carries the bound of U3 and tells together, apart and unlocked. The phase curvature turns at the same bound. The structural potential and the coherence length identified no organization, and no field reads capacity. Coherence and the Sense Index are not examined. |

**What this decides.** Seven operators have a role or a proved reduction.
Emission, Reception, Silence, Expansion and Coherence execute, the form
part of Resonance is realized through Reception, and Contraction reduces
to Silence. For the other six this section says what each needs. Two of
them, Mutation and Recursivity, need the same thing, a history of form,
and the [part on that history](#floor-rule-history-of-form) leaves both
outside with their reasons.

<a id="floor-rule-assembly"></a>
## Relations created at emissions

The support of the set has been supplied so far. This section lets an
emission create relations, by the admission of the registered Coupling
(UM), and records which supports follow. The
[tests](../tests/operators/test_floor_assembly.py) use an exact model.

**The medium and the rule.** A medium declares which units can become
related. Units start without relations. When a unit emits, every possible
partner that lies inside the quarter turn of its angle, and that no chain
of relations yet joins to it, becomes related to it by a declared
conductance. The Emission opens the decision and the partner is read
through the medium. The admission is that of the registered stage: a pair
inside the bound of U3 that belongs to two different components, and
whose own relations all lie inside that bound.

**Proposition 17 (the created support is a forest).** The registered
Coupling creates a relation only between two units that no chain of
relations joins. The relations it creates therefore close no cycle. Among
`N` units there are at most `N - 1`, and creation stops in a component once
its units are joined.

*Proof.* A relation that closed a cycle would join two units that a chain
already joins.

The registered stage was executed on three unrelated units. It created two
relations in a row and refused the third, which would have closed the
triangle.

**The boundary of a creation.** The registered stage also refuses a
creation when a unit that takes part already has a relation outside the
quarter turn. With its two-way phase writes, the registered default, it
asks this of the emitter, of its partner and of the units already related
to the emitter. With one-way writes it asks it of the emitter alone. Four
cases were executed in both settings. A unit that has moved more than a
quarter turn away from one of its relations therefore creates no other.
The model of this section first lacked this rule, and the supports below
are those of the corrected model.

**A pair.** Two unrelated equal units inside a quarter turn become related
at the next emission of either. With the
[holding event](#floor-rule-holding) the other takes the emitted form at
that event and the pair emits together from then on, by Proposition 8.
Without it the flow of the new relation moves the two apart, by
Proposition 1, and they end in alternation. Two units outside the quarter
turn stay unrelated.

### Supports that form

These are finite observations at `rho = 1/2`, with a created conductance of
0.05 and the stated starts.

| Medium and units | Composition | Outcome |
| --- | --- | --- |
| Complete, twelve equal units, three starts | Creation and the holding event | Two or three groups, each a star around its first emitter. Every relation is created in the first cycle, and each group emits as one from then on. |
| Complete, twelve units with rates spread by five percent | Creation and the holding event | **No common rhythm.** At most half of the units are reset at a common rate. A star is held by its first emitter alone, which need not be its fastest unit. |
| Complete, twelve units with rates spread by five and by fifteen percent | Creation and the exchange of capacity, without holding | One tree that joins all twelve, completed within a few cycles, and a common rhythm. Without the exchange the same rule shares none. |
| Ring of twelve and random medium of degree three with twenty units, equal units, two starts each | Creation, Reception and the exchange | **In pieces.** The forest stays in five or more components and no common rhythm spans the medium. Units that have moved apart create no further relation. |

Outside the tests, complete media of six and of twenty equal units gave
the same two or three stars. With one-way phase writes the pieces of the
two local media were larger, two to four components, and still did not
join.

### The rule in the engine

`run_floor_assembly` executes this rule. When units reach their floors,
and before they emit, each of them asks the registered Coupling stage for
its admissible partners, under the live grammar of the graph with
rejections raised. The event then runs through `run_floor_emission` on the
new support, so a new relation acts at the event that creates it. Six runs
[agree with the exact model](../tests/operators/test_floor_assembly_engine.py)
in their events, in the relations created and their order, and in the
number of pairs refused: a pair and four units with the holding event,
four units with the exchange, six on a ring with Reception and the
exchange under both settings of the phase writes, and five unequal units.

The law supplies what the stage does not derive in the set. Each item is a
declared choice.

- The stored phase of a unit is written from the angle of its form before
  every stage, and that of a held neighbor is set to the phase of its unit.
- The conductance of a created relation is declared, and the capacity of
  each unit keeps its ratio to its total conductance.
- The stage admits a new relation only above a score, by default
  `pi/(pi + 1)`, that adds the phase affinity, the Sense Index and a
  similarity of forms measured from the zero of form. The set has neither a
  Sense Index nor a zero of form. The law sets that threshold to one
  quarter, the value that the phase part alone reaches at the bound of U3,
  so that the phase gate decides. With the registered threshold the window
  would be narrower than a quarter turn and would depend on the zero of
  form.
- The stage pushes the stored phases toward each other and checks its gate
  again. The law makes that push negligible, because no rule of the set
  reads the stored phase.
- The capacity and pressure channels of the stage are off.

With a conductance law in the same run the created relations move and no
other pair becomes a relation. Every relation is then created by Coupling
under the grammar, and the law only adjusts it.

**The grammar of a creation.** The quarter turn of U3 is the admission of
every relation that this rule creates, in the model and in the engine. The
other rules of the registered grammar act only where a registered stage
executes, and the model runs none of them. Executed under live grammar
with rejections raised, one emitter created four relations in a row with
partners inside the quarter turn, and a fifth, half a turn away, was
refused by the phase gate. Only the emitter records a Coupling: a partner
executes nothing. The word of the emitter, an Emission followed by its
Couplings, is open under the closure rule of U1 and closed when Silence
follows, which the [exchange of capacity](#floor-rule-capacity-exchange)
gives.

Not every relation of this chapter is created under the grammar. The
supports of the earlier sections are supplied. The
[conductance law](#floor-rule-conductance-law) grows a relation from
nothing as a flow, without consulting any rule, and it grows the ones
between units that differ, which the phase gate would refuse to couple.

**What this decides.** Coupling has a role: it admits a pair of close
units to a relation, and the supports it builds are trees. With the
holding event it assembles equal units into groups. On a complete medium,
with the exchange of capacity, it assembles unequal units into one tree
that shares a rhythm. On a local medium the registered admission leaves
the support in pieces, because a unit that has moved apart from one of its
relations creates no other. The medium stays declared: Coupling takes its
possible partners as given.

Under the [floor on pressure](#floor-rule-pressure-floor) the same rule
was run again: a created relation then needs no other event.

<a id="floor-rule-tetrad"></a>
## The tetrad on the set

The tetrad is one of the four fundamentals of the paradigm, and no
structural field had been read on a state of the set. This section executes
the four registered fields on such states and says which rules of the set
they carry. The [tests](../tests/operators/test_floor_tetrad.py) hold the
statements that are not marked otherwise.

**How the fields are read.** The fields are executed on the support of
units, without the sinks, which have no rhythm. The stored phase of a unit
is written from the angle of its form. The stored pressure is the one that
the flow computes, sinks included. Every relation has unit length. In the
set the phase is a function of form, and the pressure a function of forms
and conductances. The four fields therefore read the form twice: the phase
gradient and the phase curvature through its angle, the structural
potential and the coherence length through its pressure.

**Proposition 18 (the rules of the set on the phase gradient).**

1. The phase difference along a relation is `2 pi` times the share of a
   turn between the angles of its two units. The holding window, the gate
   of a creation and the boundary of a creation are the condition that
   this difference is at most `pi/2`, on the relations concerned.
2. The registered phase gradient of a unit is the mean of that difference
   over its relations. It is zero exactly when every relation of the unit
   joins equal angles. Above `pi/2` some relation of the unit lies outside
   the quarter turn, and the registered Coupling then refuses the unit any
   creation.
3. For a unit whose two relations lie the same angle `D` on either side,
   the registered phase curvature is zero for `D < pi/2` and `pi` for
   `D > pi/2`.

*Proof.* The first statement is the definition of the angle and of each
rule. The second is the definition of the field, and a mean above `pi/2`
has a term above it. For the third, the neighbor phasors add up to
`2 cos D` times the phasor of the unit, which changes sign at `pi/2`.

The bound of U3 is therefore the value of the phase gradient that
separates the relations on which the events of the set act from those
which only the flow carries. It is also where the curvature of a symmetric
neighborhood turns.

### What the fields read

The readings cover forty to a hundred and twenty consecutive events after
a settled run, at `rho = 1/2`.

| State | Relations inside the quarter turn | Phase gradient of a unit |
| --- | --- | --- |
| Pair held together | All | Zero |
| Pair in alternation | None | 2.58, above `pi/2` at every reading |
| Ring of five in rotation, ring of six in two alternating classes | None | 2.2 to 2.5, above `pi/2` at every reading |
| Ring of twelve, equal units, common rhythm | None | At least 2.38 |
| Ring of twelve, rates spread by twenty percent, no common rhythm | About half, changing in time | Above `pi/2` at about half of the readings |

Outside the tests, a complete support of four in two held groups read its
two inner relations inside the quarter turn and the gradient of every unit
at 1.69. A random graph of degree three with twenty units in a common
rhythm read the gradient of every unit above `pi/2`, with one relation in
twenty inside the quarter turn at times.

The phase gradient tells three organizations apart. Together, it is zero.
Apart in a common rhythm, it stays above the bound of U3 at every unit.
Without a common rhythm it crosses that bound back and forth. The other
fields did not tell them apart. The spread of the structural potential is
zero for a pair held together and otherwise near the same value with and
without a common rhythm, 0.76 and 0.70 on the ring of twelve. Outside the
tests, the coherence length gave values without order across the states,
and its fit was unstable on the ring without a common rhythm.

**U6.** The registered policy of U6 compares the structural potential of
two snapshots and asks a mean change below `pi/2`. Between consecutive
events of an alternating pair, of a ring of six and of a complete support
of four the mean change stayed below 0.9. The policy is met at every event
read, and no event of the set comes near its limit.

**What the tetrad does not read.** None of the four fields reads capacity:
two supports with the same forms and different rates give the same four
fields. The tetrad sees neither the tempo of a rhythm nor the spread of
rates on which the [exchange of capacity](#floor-rule-capacity-exchange)
acts.

**What this decides.** In the set one field of the tetrad carries rules,
the phase gradient: the bound of U3 is a value of it, and through it the
grammar and the tetrad meet. The phase curvature turns at the same bound.
The structural potential and the coherence length are read from a pressure
that the sinks dominate, and they identified none of the organizations
read. The tetrad is a view of form and leaves capacity out.

<a id="floor-rule-levels"></a>
## Groups as units and the nested node

The [account](#floor-rule-operator-account) left one operator and one rule
of the grammar: the nested node of Self-organization (THOL) and U5 on
nested structure. A held group was the candidate for a unit of a next
level. This section derives the law of a group whose units have different
relations with the outside, executes the registered stage on a unit of the
set and says what its nested node is there. The tests are those of the
[groups](../tests/operators/test_floor_groups.py), of the
[groups in the research law](../tests/operators/test_floor_groups_engine.py)
and of the [nested node](../tests/operators/test_floor_nested_node.py).

### A group as one unit

Write `r_i` for the intrinsic rate of a unit, `g_i` for its sink
conductance and `k_ij` for the conductance of a relation.

**Proposition 19 (a group as one unit).** Let `G` be a set of units.

1. Between events, for any forms,

   $$\sum_{i\in G}\frac{1}{r_i}\frac{dx_i}{dt}=\sum_{i\in G}\Bigl[g_i\,(s-x_i)+\sum_{u\notin G}k_{iu}\,(x_u-x_i)\Bigr].$$

   The relations inside the group do not appear. When the forms of the
   group are equal, this is the form row of one unit: its inverse
   intrinsic rate is the sum of theirs, its sink conductance is the sum of
   theirs, and so is its conductance to each outside unit.
2. Let the units of `G` share their intrinsic rate and their sink
   conductance `g`, let every form lie between the floor and the raised
   form, and let the forms of `G` be equal at one time. Until a unit of `G`
   executes an event, the Euclidean norm of the differences of its forms
   from their mean stays below

   $$\varepsilon=\frac{X\,\eta}{g+\lambda_2+\kappa},\qquad
   \eta^2=\sum_{i\in G}\Bigl(\sum_{u\notin G}\bigl|k_{iu}-\bar k_u\bigr|\Bigr)^2 .$$

   Here `k_u` with a bar is the mean over the group of its conductances to
   the outside unit `u`, `lambda_2` is the second eigenvalue of the
   Laplacian of the conductances inside the group, and `kappa` is the
   least total outside conductance of a member.
3. Under the same conditions let every two units of `G` be related and
   let the [holding event](#floor-rule-holding) act. If
   `sqrt(2) epsilon <= d_lo` and no unit of `G` receives from outside
   between two emissions of `G`, then at each emission of its lowest unit
   every other unit of `G` takes the raised form, and the group repeats.

*Proof.* The form row of a unit is
`(1/r_i) dx_i/dt = g_i (s - x_i) + sum_j k_ij (x_j - x_i)`. In the sum over
the group every relation inside it appears twice with opposite signs,
because `k_ij = k_ji`. With equal forms `x` the right side is
`(sum_i g_i)(s - x) + sum_u (sum_i k_iu)(x_u - x)`.

For the second statement write `d_i` for the form of a member minus the
mean `m` of the group, `L` for that Laplacian, `kappa_i` for the total
outside conductance of a member and `b_i = sum_u k_iu (x_u - m)`. The
`d_i` add up to zero, so

$$\frac{1}{r}\frac{d}{dt}\frac{|d|^2}{2}=-g\,|d|^2-d^{\mathsf T}L\,d-\sum_i\kappa_i d_i^2+\sum_i d_i\,(b_i-\bar b).$$

The first three terms are at most `-(g + lambda_2 + kappa) |d|^2`. In the
last one `b_i` minus its mean is `sum_u (k_iu - k_u bar)(x_u - m)`, and no
two forms differ by more than `X`, so its norm is at most `X eta`. Then
`d|d|/dt <= r (X eta - (g + lambda_2 + kappa) |d|)`, and `|d|` starts at
zero.

For the third, when the lowest unit of the group is at its floor every
other one stands above its floor by at most the largest difference of two
forms, which is at most `sqrt(2) |d|`. Inside the low band of the window
it takes the raised form. The forms are equal again and the second
statement applies anew.

Call the support of groups the one on which each group is the unit of
the first statement. That statement extends
[Proposition 7](#floor-rule-operator-account) to groups of unequal sizes
and rates. A complete bipartite support of two and three units, started
with equal forms in each part, runs as two units of rates one half and one
third and sink conductances two and three: over forty events in the exact
model and over ten in the research law. It is also the chain rule that the
[grammar](UNIFIED_GRAMMAR_RULES.md) states for U5, with the mean weighted
by the inverse rates as the form of the parent. The
[condition of an exact closure](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#11-u5-exact-scale-dynamics-and-coherence-ordering-are-separate)
is the balance of Proposition 7. Without that balance the holding event
erases the spread of the group at each of its emissions, so what the
group hides from its mean never grows beyond `epsilon`.

**The emission of a group.** A held group emits when its lowest unit
reaches the floor. Its mean then stands above the floor, by at most
`epsilon`, where the unit of the support of groups would still fall. These
are finite observations on two complete groups of three units joined by
one relation of conductance 0.2, started at 0.1 and 0.6 of a turn, at
`rho = 1/2` and unit sink conductance. The departure is that of the first
emission of each group from the one of its unit on the support of groups,
in periods of a unit alone.

| Conductance inside | Largest spread | `epsilon` | Departure |
| --- | --- | --- | --- |
| 0.3 | 0.0098 | 0.043 | 0.0099 |
| 1 | 0.0070 | 0.020 | 0.0076 |
| 3 | 0.0036 | 0.0082 | 0.0042 |
| 10 | 0.0014 | 0.0026 | 0.0014 |
| 30 | 0.0005 | 0.0009 | 0.0005 |

The tests hold the bound at 0.3 and 3, the order of the five departures
and the first and last of them. With 0.3 inside, the departure was 0.0025
at an outside conductance of 0.05 and 0.020 at 0.4. Outside the tests, the
departures added up over twelve cycles as a period shorter than that of
the support of groups by about half a percent.

The spread also stayed inside `epsilon`, and every emission was that of a
whole group, on a pair of groups of three and four units joined by two
relations and on a ring of three groups of three. The condition of the
third statement is sufficient and not necessary: it fails on the ring,
and on the pair at a conductance of 0.01 inside, and both stayed whole.
Without the window a group does not emit as one. The research law runs
the pair of groups of three under the holding event as the exact model
does, over eight events, and the two members without an outside relation
led each of them.

**What the unit of a group does not carry.** When a unit related to one
member emits within a quarter turn of it, that member alone takes its
form. On the support of groups the whole group would. In the runs above
the groups stood further apart and no such event occurred. Unequal rates
inside a group add the lag of
[Proposition 9](#floor-rule-holding), which is not bounded here with a
coupling.

### The registered stage

The registered Self-organization stage was executed under live grammar on
a unit of the set after its Emission. Two things are supplied and belong
to no rule of the set: a history of form for the unit, and Expansion with
its form part off as the destabilizer that the grammar asks.

| Executed | Result |
| --- | --- |
| The grammar | Admits the word Emission, Expansion, Self-organization, Silence. Refuses the stage without a destabilizer among the last operators of the unit, and the word without its closure. |
| Without a history of form | The stages of the set keep none. The stage then reads no acceleration and changes nothing: the pressure it writes is refreshed. A history of a smooth fall gives the same. |
| A history across the emission | Two samples of the fall and the form after the rise have a second difference of `X + 0.04`, above the registered threshold of 0.1. The stage creates a child node. |
| The child | It has no relation. Its form is 0.3 of the form of the parent, plus `1/(2 pi)` of the difference from the parent to the plain mean form of its neighbors, sink included, plus `1/(4 pi)` of the circular variance of their phases, which is zero here. The sum is bounded to `[0, 1]`. Its capacity is 0.95 of that of the parent, its phase is that of the parent and its pressure is zero. |
| The parent | Unchanged in form, capacity and phase. It records the child. |
| Repetition | Each execution creates one more child. Three executions gave three equal children. |
| The zero of form | With the sink at 0, -0.6 and -1 and the same heights above it, the child stood 0.19, 0.61 and 1.00 above the sink. |
| The research law | Refuses the graph. A unit is a node of positive capacity, and it needs a positive total conductance. |
| The Coupling of a birth | The registered [policy](THOL_BIRTH_AND_TRANSPORT.md) relates a parent to its one isolated child through the Coupling stage. With the sink at zero form the stage admitted the pair, gave the relation its link score as conductance, 0.81, and moved the capacity of the parent toward that of the child. With the sink at -0.6 it refused the pair at its link admission. With several isolated children the policy abstains. |

**What U5 reads.** The sequence rule of U5 reads a declared depth of
Recursivity. A depth above one needs Coherence or Self-organization within
three operators, so Self-organization is there a stabilizer of a scale and
not what the rule checks. A word that nests a node without a deep
Recursivity is outside the rule. The stage checks the records of its own
hierarchy: the children exist, name their parent and form no cycle. The
target `C_parent >= alpha sum C_child` is a reader of stored pressure and
stored rate with a supplied factor. On the nested pair it is unavailable,
because no rate is stored. With the rate supplied as the capacity times
the pressure, the child at rest has a coherence of one and the falling
parent 0.33, so the target fails at a factor of 0.5 and holds at 0.3.

### A child related to its parent alone

After the Coupling of a birth the child is a unit with one relation and no
sink.

**Proposition 20 (a child related to its parent alone).** Let a child of
capacity `lambda` have its parent as its only relation.

1. Between events `dx_c/dt = lambda (x_p - x_c)`, whatever the conductance
   of the relation, so

   $$x_c(t)=x_c(0)\,e^{-\lambda t}+\lambda\int_0^t e^{-\lambda (t-t')}\,x_p(t')\,dt' .$$

   The form of the child is a mean of the past forms of its parent over
   the time `1/lambda`.
2. Its form moves toward the band between the floor and the raised form
   of its parent and stays inside it. With a floor below that band the
   child never emits.
3. Let the parent have its sink and its children as its only relations.
   In a periodic state its period is `X / (r g <x_p - s>)`, the boost over
   its sink rate times its mean height above the sink, and the mean form
   of each child is the mean form of the parent.

*Proof.* The default form row divides the pull of every neighbor by the
total conductance of the node, so a node with one relation has the
pressure `x_p - x_c`, and its capacity is its rate. The formula is the
solution of that linear row. The rate of the child has the sign of
`x_p - x_c`, and `x_p` lies in the band. Over a period the child returns
to its form, so the integral of `x_p - x_c` vanishes, and with it the pull
of the child on the parent. The parent falls by `X` over the period, which
its sink alone then accounts for: `X = r g T <x_p - s>`.

The child is in the set a record of the form of its parent, and its
parent reads it through the flow. With a rate of 0.03 and a conductance
of 0.3 the child stayed within 0.005 of the boost of the mean form of its
parent, and the period met the identity. At a rate of one the period of
the parent was longer than that of a unit alone by 0.4, 1.2 and 3.4
percent at conductances of 0.1, 0.3 and 0.83. The child restores no
rhythm: after a kick of a tenth of the boost to the parent, its later
emissions kept between 1.00 and 1.17 of the delay of its first one, in
three cases. The [echo of Recursivity](#floor-rule-history-of-form) left
four ninths of a kick to a unit alone with a matched clock.

The research law runs that pair. After the registered stages nested the
child and related it, the law took a declared conductance of 0.3, the
capacity of each by its total conductance and no floor for the child. Only
the parent emitted, and seven events agreed with the exact model.

### What this decides

- **A level.** A group of the set is a unit of the same law. It is one
  exactly when it is balanced, for any sizes and rates. Held with unequal
  outside relations it is one within `epsilon`, and it emits with its
  lowest unit. The level needs the holding event and nothing else, and the
  research law runs it without a change.
- **The nested node.** The registered stage does not realize that level.
  It creates a child below one unit, from the form and the neighbors of
  that unit, and leaves the unit as it was. Nothing of a group enters it.
- **Left outside.** Given a history, the gate of the stage opens at every
  emission and adds a child each time. The form of the child and the
  admission of its Coupling read the zero of form, which the set leaves
  free. Related to its parent, the child is a record of its mean form that
  no requirement asks for.
- **U5.** Its sequence rule reads a depth of Recursivity, which the set
  does not use. Its chain rule is the first statement of Proposition 19.
  Its target on coherence is a reading with a supplied factor.
- **The thirteen operators.** Each now has an executed account. Emission,
  Reception, Silence, Expansion, Coherence and Coupling execute in the
  research laws. Resonance is realized through Reception and Contraction
  reduces to Silence. Dissonance and Transition are reduced as writers of
  pressure. Mutation, Recursivity and Self-organization are left outside
  with their reasons. Under the floor on pressure Dissonance also executes,
  in the [cycle](#floor-rule-cycle).
- **What the set does not carry.** Six of the seven operators that do not
  execute act on a stored phase or a stored pressure, or read a history
  of form: Resonance in its phase step, Dissonance, Transition, Mutation,
  Recursivity and Self-organization. At this point the set carries none
  of the three: it reads an angle from form, refreshes its pressure and
  keeps no history. Coherence executes and writes a pressure that the
  set refreshes. The [next section](#floor-rule-phase) carries the
  phase.

<a id="floor-rule-phase"></a>
## The phase of the set

The paradigm has a phase among its primitives. The set had none: its rules
read an angle written from form, and a form-derived angle is no phase unless
the complete law keeps the two equal. This section shows that the angle is a
coordinate of the set with a row of its own, says what the capacity is in
that row, lets the research law carry the angle as the stored phase and
executes on it the registered operators that move phase. The tests are those
of the [phase](../tests/operators/test_floor_phase.py) and of the
[phase in the research law](../tests/operators/test_floor_phase_engine.py).

### The form row is a row for the angles

Let the units share the sink form `s`, the floor and the raised form `R`.
Write `h = R - s`, `T = ln(1/(1 - rho))` and
`phi_i = ln(h / (x_i - s)) / T` for the angle of a unit, in turns.

**Proposition 21 (the phase row).**

1. Between events

   $$\frac{d\varphi_i}{dt}=\frac{r_i}{T}\Bigl[g_i+\sum_j k_{ij}\bigl(1-e^{-T(\varphi_j-\varphi_i)}\bigr)\Bigr].$$

2. An Emission takes the angle of its unit from one to zero and moves no
   other angle.
3. A stored phase `theta_i = 2 pi phi_i` that follows the first two
   statements is the angle of the form at every time: the complete law of
   the set keeps the identification.
4. A move of the angle of a unit by `Delta` turns is the dilation
   `x - s -> (x - s) exp(-T Delta)` of its form about the sink.

*Proof.* The chart gives `x_i - s = h exp(-T phi_i)`, a bijection between
the forms above the sink and the angles. Then
`d phi_i/dt = -(dx_i/dt) / ((x_i - s) T)`. In the form row
`(1/r_i) dx_i/dt = g_i (s - x_i) + sum_j k_ij (x_j - x_i)` the ratio
`(x_j - x_i)/(x_i - s)` is `exp(-T (phi_j - phi_i)) - 1`, which gives the
first statement. Emission takes the form from the floor, where the angle is
one, to the raised form, where it is zero. The third statement follows
because the row and the event are those of the form in another chart. The
fourth is the chart applied to `phi_i + Delta`.

Reception and the holding event move a form, and its angle moves with it
through the chart: a mix `m` toward an emitter takes `exp(-T phi)` to
`(1 - m) exp(-T phi) + m`. The research law writes the stored phase again
from the forms before every stage that reads it.

A [test](../tests/operators/test_floor_phase.py) integrates the row on its
own, with a reset at one turn, and meets the emission times of the exact
model of a pair and of a ring of five within `2e-5`.

**Capacity is the free angular rate.** Without relations the row is
`d theta_i/dt = 2 pi r_i g_i / T`: the capacity of the unit times
`2 pi / T`. With relations the capacity enters by the share of the sink in
the total conductance of the unit. The registered
[phase model](../src/tnfr/dynamics/phase_evolution.py) takes the capacity as
the free angular rate as a premise. In the set that relation follows from
the form row, and the two agree for a unit alone at the sink ratio
`rho = 1 - exp(-2 pi)`, where `T` is `2 pi`.

**The coupling of two angles.** A relation advances the unit that is behind
and holds back the one that is ahead, by `1 - exp(-T Delta)` for the
difference `Delta` of their angles. That function is no function of the
difference on the circle: the point of emission is marked. Between events
it draws two close angles together, with the slope `T` at equal angles.
After an emission the emitter stands almost one turn behind its relation,
which it holds back with the weight `rho/(1 - rho)`. That is how the same
relation draws angles together and drives emissions apart, as
[Proposition 1](#floor-rule-alternation) states in forms. The registered
phase model uses the sine of the difference over the neighbors inside the
gate of U3 instead, which is odd and has no marked point.

**The rules of U3 read this phase.** The holding window, the gate of a
creation and its boundary are conditions on the angle, so
[Propositions 8, 9, 17 and 18](#floor-rule-tetrad) hold as stated for the
stored phase that the law carries. A phase advanced by the capacity alone,
the first term of the row, is the angle only without relations.

### A step of phase

Operators that move phase have, by the fourth statement, an action on form.
The simplest is a step toward an emitter.

**Proposition 22 (a step of phase toward an emitter).** After each
emission let every related unit inside the gate of the emitter move its
angle toward it by the share `c` of the gap. For two equal units a small
lead is then multiplied over one cycle by `mu (1 - c)^2`, with the `mu` of
Proposition 1. Emitting together is stable exactly when

$$c>1-\mu^{-1/2}.$$

*Proof.* Over a cycle without the step a small lead is multiplied by `mu`.
A cycle holds two emissions. At each of them the unit that did not emit
stands inside the gate, a small angle from the emitter, and the step
leaves `1 - c` of that angle. The chart is smooth at the floor and at the
raised form, so a small difference of forms is multiplied by the same
factor.

The exact model meets that factor within `2e-4` at couplings of 0.1, 0.3
and 0.45 and three shares. The share needed is 0.008, 0.040, 0.106, 0.234
and 0.510 at `q` of 0.1, 0.3, 0.5, 0.7 and 0.9, at `rho = 1/2`. The
registered operators carry two such shares.

| Registered phase action | Share | Holds a close pair below |
| --- | --- | --- |
| Resonance (RA), phase step | `1/(4 pi)`, 0.080 | `q` of 2.14, 0.436 and 0.073 at `rho` of 0.2, 0.5 and 0.8 |
| Coupling (UM), phase push | `1/(pi + 1)`, 0.242 | `q` of 3.05, 0.708 and 0.151 at `rho` of 0.2, 0.5 and 0.8 |

These are finite observations at `rho = 1/2` with the share of Resonance.
At `q = 0.3` a pair started 0.02 of the boost apart ended emitting
together, with the period of a unit alone, and the same pair started 0.2
apart kept its alternation: two states, as with the
[holding event](#floor-rule-holding). At `q = 0.6`, beyond the derived
value, a close pair did not end together. It locked at a short lag inside
the gate, with unequal intervals between its emissions.

### The phase in the research law

`write_floor_phases` writes the stored phase of every unit from the angle
of its form. `commit_floor_phases` moves the form of a unit by the dilation
that a move of its stored phase asks, and writes every phase again. With a
declared `consensus`, `run_floor_emission` carries the phase through a run.
After each Emission stage a unit related to an emitter and within the U3
limit of it executes the registered Coupling on its relations, and the law
commits the move of its phase to its form.

Three things are supplied by the law and belong to no registered rule. The
dilation is a rule of the law: it keeps the form the chart of the phase. A
sink has no rhythm, and the law writes its stored phase half a turn from
its unit, outside every gate. The Coupling stage runs with its link,
capacity, pressure and two-way writes switched off, so that it writes the
phase of its target alone.

| Registered stage | What it wrote | After the commit |
| --- | --- | --- |
| Coupling (UM) on its relations | The stored phase of its target, by its registered share of the gap to the circular mean of its neighbors inside the gate. Form and capacity unchanged. | The unit moves that share toward its neighbors. Runs of a pair from two starts, a path of three, a complete support of four and a ring of five agree with the exact model, event by event. |
| Resonance (RA) | Form by `1/(2 pi)` of the gap to the emitter, capacity by `1 + 1/(8 pi)`, phase by `1/(4 pi)` of its gap. | A unit at 0.85 of a turn, about to emit, ends at 0.69: the form part throws it back by 0.17 of a turn and the phase part advances it by 0.012. |
| Transition (NAV) | The stored phase, forward by 0.2 radians in the regime of the unit run, which is 0.032 of a turn. Form unchanged. | The unit stands that share further in its fall. |
| Mutation (ZHIR) | The stored phase, back by 0.25 radians, which is 0.040 of a turn, admitted on the rise of an emission with the context its grammar asks. Form and capacity unchanged. | A shift of the rhythm of the unit by that share. The unit, which had just risen, then stands above its raised form. |

### What this decides

- **The phase emerges.** It is the angle of the form, and its row follows
  from the form row. The capacity gives its free rate and the relations
  give its coupling. No parameter is added.
- **U3 acts on a phase that the law keeps.** The window, the gate and the
  boundary read the stored phase.
- **Coupling has a second role.** Its phase push holds close units together
  below a derived coupling, 0.708 at `rho = 1/2`, and the research law
  executes it.
- **Resonance.** Its phase step alone would hold a pair below a coupling of
  0.436. Its registered stage moves form at the same time, which throws
  back a unit that is about to emit, so the stage as registered holds no
  pair.
- **Transition and Mutation** are shifts of the rhythm of a unit, by the
  identity of the fourth statement. No requirement asks for one.
- **Still supplied.** The dilation, the phase of a sink and the switched
  off writes of Coupling.
- **Not carried.** A stored pressure and a history of form.

<a id="floor-rule-pressure-floor"></a>
## A floor on the pressure

The floor of the set reads the form of a unit. The historical founding
document of the paradigm states its thresholds on the reorganization of a
node, its `DeltaNFR`, and names resonance, a shared frequency and phase, as
what keeps a node ([reading](BIBLIOGRAPHIC_METHODS.md#the-historical-founding-document-and-the-floor-rule-set)). This section
reads the floor on the pressure of a unit instead of on its form and
records what follows. The owner decided on 2026-12-03 to take this floor
as the direction of the line, beginning with the family of floors between
the two. Every result above this section was obtained under the floor on
form and stays as it is. The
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
of [Proposition 1](#floor-rule-alternation). Here it shrinks. The raised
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

### The family between the two floors

Let the floor read the sink term of a unit and the share `lambda` of its
relations: a unit emits when
`g_i (x_i - s) + lambda sum_j k_ij (x_i - x_j)` falls to `g_i (f - s)`. At
`lambda = 0` this is the floor on form and at one the floor on pressure.
The flow keeps every relation whole. The method is the firing map of two
relaxation oscillators, whose double iteration is the return map of a pair
([reading](BIBLIOGRAPHIC_METHODS.md#relaxation-oscillators-and-the-floor-on-pressure)).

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
recorded [earlier](#floor-rule-alternation), 0.916 and 0.757 at `q` of 0.5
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

### A write of pressure as a move of form

**Proposition 25 (a write of pressure).** Let a unit have the pressure `p`
and let `x*` be the conductance-weighted mean form of its neighbors, sink
included. With those neighbors held, the form at which its pressure is
`c p` is `x* + c (x - x*)`: the unit moves toward that mean for `c < 1`
and away from it for `c > 1`, and its outflow is multiplied by `c`. For a
unit without relations the move is a move of its angle by `ln(1/c) / T`
turns.

*Proof.* The pressure is `x* - x`, and the outflow is minus the pressure
times the total conductance. Without relations `x*` is the sink form and
the chart of the [phase](#floor-rule-phase) gives the angle.

The registered Coherence (IL) multiplies the stored pressure by
`pi/(pi + 1)` and the registered Dissonance (OZ) by its reciprocal. As
moves of form they are inverse to each other. At `rho = 1/2` Coherence
advances a unit alone by 0.399 of a turn and Dissonance sets it back by
the same. Under the floor on pressure a unit that Coherence brings to its
level emits.

### In the research law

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
[dilation](#floor-rule-phase) of a move of phase is.

### Unequal rates under the floor on pressure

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
that the flow removes. Under the floor on form the flow of a relation held
about one percent of its coupling, and the holding event a quarter.

**Observed beyond it.** A pair locks at a ratio of whole numbers, as
unequal relaxation oscillators do ([reading](BIBLIOGRAPHIC_METHODS.md#relaxation-oscillators-and-the-floor-on-pressure)). At `q = 0.3` and a
slowdown of one half the slower unit emits once for two emissions of the
faster, each time together with it. At a slowdown of 0.2 it emits six
times for seven.

**Observed on supports**, at `q = 0.3` and one start each.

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
([reading](BIBLIOGRAPHIC_METHODS.md#the-historical-founding-document-and-the-floor-rule-set)).

### The exchange of capacity under the floor on pressure

Under the floor on form the
[exchange of capacity](#floor-rule-capacity-exchange) never ends: units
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
[Proposition 14](#floor-rule-capacity-exchange) says. The exchange moves
capacity from fast units to slow ones until they emit together, and then
it stops. The research law executes it with the floor on pressure: thirty
events of the first pair agree with the exact model, and its Expansion,
Coherence and Silence stages run only at the emissions of a single unit.
The Emission stages of one instant are one event of the law.

### The conductance law and the holding event under the floor on pressure

Under the floor on form the [conductance law](#floor-rule-conductance-law)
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
[holding event](#floor-rule-holding) acts inside the gate of U3, which is
wider at a weak coupling. At `q = 0.1` a unit slower by 0.15, beyond the
tolerance of Proposition 26 and inside the quarter of Proposition 9, lost
the common rhythm without the event. With it the faster unit led every
event and the slower one took its form. Under this floor the event is no
longer what brings equal units together. It is a wider tolerance for a
slower unit at a weak coupling.

The research law runs both under the floor on pressure and agrees with the
numerical model on
[one run of each](../tests/operators/test_floor_pressure_relations_engine.py).

### A rule for Coherence and Dissonance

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

Under such a rule U2 and U4 would act on moves of form: a unit could be
set back only after it has stabilized, and twice at most. The rule is not
adopted in the research law. Its Coherence half works against the
resonance that it should stabilize, and for a unit alone the Coherence
that the grammar asks and the Dissonance that follows it cancel. What the
founding document gives to Coherence, a reorganization that comes to rest
and a phase adjusted to the environment, is what the floor on pressure and
the [step of phase](#floor-rule-phase) already do.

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

### Relations created under the floor on pressure

Under the floor on form a [created relation](#floor-rule-assembly) needs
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
| The same three at fifteen percent, and the complete medium at thirty, with the [exchange of capacity](#floor-rule-capacity-exchange) | 0.3 | One tree and one common emission, within 160 events on the complete medium and within 440 on the other two. The exchange then stops. |

Equal units keep their rhythms, so two pieces that stand apart never meet.
Unequal rates carry the pieces past each other, and the pairs of the
medium come inside the quarter turn at some emission. Unequal rates are
what completes the tree, and the declared conductance decides whether the
tree emits as one.

The medium is a graph of possible relations and the gate of U3 makes the
admitted ones depend on the state, as the effective coupling graph of
oscillators whose coupling vanishes on an interval of phase differences
does ([reading](BIBLIOGRAPHIC_METHODS.md#state-dependent-supports-and-the-creation-of-relations)). The third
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
### The cycle of Emission, Coherence and Dissonance

The founding document gives a node a cycle. It emits, its reorganization
comes to rest, and a signal that reaches it out of phase puts it in
dissonance. The research law now executes that cycle under live grammar.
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
([reading](BIBLIOGRAPHIC_METHODS.md#events-at-one-instant-in-the-cycle)).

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
  [exchange of capacity](#floor-rule-capacity-exchange) the same law
  executes Coherence without carrying its write into form: the two
  readings of that operator are kept apart.

**What this decides.** The cycle of the founding document is executable in
the set, and the grammar acts on it. U4a lets a unit be set back only
after it has emitted, and U2 bounds how often. Coherence after an Emission
has a function of its own: it widens the tolerance of a pair for unequal
rates. The cycle is not adopted into the set. At a weak coupling it keeps
a star from a common rhythm and leaves a tree in groups, where the floor
alone reaches one emission.

**What it changes.**

- The [prediction](#floor-rule-requirements) of the set reverses: equal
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
- With equal units nothing but one common emission was seen. Unequal
  rates differentiate an organization: domains that emit as one unit,
  locked at ratios of whole numbers.
- The level of the floor stays supplied. It is a level of pressure.

**The founding document and the set.** These are readings of a historical
text. They orient questions and prove nothing.

| In the founding document | In the set |
| --- | --- |
| The structural frequency is the number of coherent events of a node per unit time. | A unit emits at a rate proportional to its capacity. |
| The phase of a node is the stage of its cycle in which it stands, and two nodes couple when they are in phase. | The [phase](#floor-rule-phase) is the angle of the form in its own cycle, and the rules of U3 read it. |
| Thresholds of existence, stability, mutation and collapse are stated on the reorganization of the node. | The floor of the set reads the form. This section reads it on the pressure. |
| Resonance, a shared frequency and phase, is the founding law, and its formal expression is that the phase of the field tends to that of the node. | Under the floor on form two units alternate, and a [holding event](#floor-rule-holding) or a [step of phase](#floor-rule-phase) brings them together. Under the floor on pressure they come together by the rule itself. |
| Coherence brings the reorganization of a node to rest, and Dissonance is activated when an incoming signal does not fit in phase. | The research law executes that [cycle](#floor-rule-cycle) under live grammar. It shortens the way of a pair to one emission, and at a weak coupling it keeps a star and a tree from it. |
| Coupling asks a small phase difference and similar forms. | The registered stage [creates a relation](#floor-rule-assembly) under those two conditions. Under the floor on pressure that relation alone brings its two units to one emission. |
| Expansion multiplies nodes in phase with their origin, Contraction condenses several forms into one pulse, and Recursivity repeats a pattern across scales. | The registered Expansion and Contraction dilate form and capacity. In the set a group forms around an emitter, a held group emits as one unit, and a [group is a unit of the same law](#floor-rule-levels). |

**Open.** The critical share is derived for a pair. Under the floor on
pressure no sweep over ratio, coupling and size has been run. That a tree
of equal units reaches one emission is observed and not proved. Why
Coherence after each Emission leaves a tree in groups at a weak coupling
is not derived, and no bound on the events of one instant is proved.

<a id="floor-rule-requirements"></a>
## Against the requirements

| Requirement | Status in this set |
| --- | --- |
| R1 | Met by construction. The flow reads neighbors, Emission reads its own node and Reception reads the emitters among its relations. A sink and a potential support are declared media. |
| R2 | Proved for one unit: a rhythm exists for `rho < 1`. For a pair a common rhythm with a nonzero lag is proved and its range against unequal rates is observed. Observed on regular supports of up to sixty equal units. Not reached on random irregular supports of twenty to thirty units, with or without Reception, and lost on a ring of thirty at a spread of rates of five percent without Reception. Its [tolerance of unequal rates](#floor-rule-unequal-rates) is derived for a pair in two limits and measured on three supports: Reception at the registered mix carries a spread of five percent on sparse supports of thirty, and the holding event with Reception carries ten percent on a complete support of twelve. With the [exchange of capacity](#floor-rule-capacity-exchange) one composition carries the sparse, complete and irregular supports tried, up to a spread of fifty percent. Open: other sizes, and the time that the exchange needs on a large sparse support. |
| R3 | Partly. Winding and firing order are candidate criteria, and formation and return are observed on small graphs. The silent set of a split is a second candidate: it is acquired, it persisted under a kick and its threshold is derived for a driven unit. A [held group](#floor-rule-holding) is a third: an emitter and the units that take its form. It took a kicked unit back within three events, and a pair without coupling tolerates a slowdown of a quarter. A held group of equal units is a [unit of the same law](#floor-rule-levels) within a derived bound. Under the [exchange of capacity](#floor-rule-capacity-exchange) the silent set does not persist, and the acquired rates take its place. No general definition and no proof of persistence. |
| R4 | Met between events, where the flow is the relaxation of the [first reading](OPERATOR_MECHANISMS.md#default-law-readings). The return of a triangle and the slopes of a locked pair are observed. With the conductance law a lost relation returns in the numerical model. |
| R5 | A candidate law on a declared potential support, executed by the research law and checked against a numerical model over short runs. Which pairs belong to the support is supplied. Relations can also be [created at emissions](#floor-rule-assembly) on a declared medium, which builds trees. |
| R6 | Forms, rates and conductances are sufficient for the set's own law. Of the reduced observations, the phase gradient of the [tetrad](#floor-rule-tetrad) tells together, apart and unlocked on the states read, and no field of the tetrad reads capacity. |
| R7 | Six primitives: form, intrinsic rate, support, the form row, Emission and Reception. The conductance law is a seventh where relations change. The holding event adds none: it is Reception with a mix of one inside the quarter turn. The [phase](#floor-rule-phase) adds none: it is the angle of the form. The exchange of capacity adds one event on capacity. |

### What the present primitives become

Form, capacity, support, the default form row, Emission and Reception are
kept. Phase is the angle of the form, carried with a row of its own
([phase](#floor-rule-phase)). Stored pressure, the Sense
Index, the selector, the grammar rules and the other eleven operators are
not needed by R1, R2 or R4 in the set without its options. The
[exchange of capacity](#floor-rule-capacity-exchange) uses Silence and
Expansion and, by one rule of the registered grammar, Coherence. Coupling
under U3 does not realize the conductance law.

**Coherence.** In this set a relation produces coherence: its flow brings
two forms together. Its conductance is not a measure of coherence. Under
the conductance law it settles at a gain times the mean form difference,
so it is large where two units disagree and vanishes where they coincide.
The registered Coherence (IL) does something else. It shrinks stored
pressure, which for the form row is a capacity reduced for one step, as
the [classification](OPERATOR_MECHANISMS.md#primitive-classification)
shows. It holds a form and does not join it to its neighbors.

The set does not reproduce the first five
[milestones](RESEARCH_PROGRAM.md#milestones-in-collective-organization).
Each of them consumes phase with the U3 condition, stored pressure as a
register or the selector. They remain results of the present formalization.

### The prediction

In this set two equal units joined by a relation do not emit together.
Without Reception zero lag is unstable for every admissible coupling, with
the factor `mu` per cycle. With Reception a unit that has not emitted is
raised by its neighbor and emits later. In both cases the pair alternates.
Three equal units joined to each other emit in rotation.

Two established models say the opposite. Two equal phase oscillators with
attractive coupling obey `d psi/dt = -2K sin psi` for their phase
difference, so zero lag is stable for every `K > 0`. Equal pulse-coupled
units with a concave rise, in which a firing advances the others, reach a
common firing time from almost every initial state. The measurement that
separates them is the lag of two equal relaxation units joined by a
diffusive relation: zero or half a period, and the growth of a small lag
per cycle.

The prediction belongs to the set as stated: a rise by Emission, and a
Reception that raises the neighbors. A rule in which a firing advances the
neighbors toward their own firing is the pulse-coupled model and is not
this set.

With the [holding event](#floor-rule-holding) the prediction for a pair
changes. Emitting together becomes a second state, reached from at least
half of the starts. Events keep it and the flow does not: a small lag is
removed at the next emission, where without the event it grows by `mu`
per cycle. The same measurement separates the two variants of the set.

With the [exchange of capacity](#floor-rule-capacity-exchange) units of
unequal rates share one emission count on every support tried. What a
measurement would see is the rate of a unit falling after its own
emission and rising at those of its relations.

### Limits

- The numerical model of the conductance law advances forms and
  conductances by RK4 with a step of 0.02 or 0.04 and carries no error
  certificate. The engine runs of that law cover four units of time.
- Outside the [sweep](#floor-rule-robustness) every observation has one
  start per case, or the few starts stated, at `rho = 1/2`. No stability
  is proved: Propositions 1, 2 and 4 prove that firing together is
  unstable.
- The sweep stops at sixty units. The conductance law and the splits
  were not swept.
- The complete supports of three and five and the rings of seven under the
  conductance law were run outside the tests. Three units ended as a path
  with its two leaves firing together. Five kept a common rhythm with
  unequal conductances. A ring of seven kept its rotation and returned
  after a loss with the winding 4 after 3.
- The potential support, the floors, the boost, the mix and the sink
  levels are supplied.
- The [holding event](#floor-rule-holding) takes its window from U3, and
  nothing in the set derives a quarter turn. Its angle is read against
  the free fall of a unit and not against its coupled fall. The
  tolerance of Proposition 9 with coupling is computed and not derived.
- The [exchange of capacity](#floor-rule-capacity-exchange) takes its rise
  from a registered step, and nothing in the set derives its size. Bounded
  rates are proved for a free pair and observed elsewhere. Its supports
  have one draw and one start each. Within a cycle the rates of a support
  moved apart by factors of up to six.
- The [sweep of unequal rates](#floor-rule-unequal-rates) has one coupling,
  one sink ratio, supports of twelve and thirty units, a uniform spread
  and three draws. Its common rhythm is a count of resets over the last
  hundred events per unit, within one: a slip rarer than that is not
  seen. Proposition 12 is of first order and carries no bound on its
  remainder.
- The supports of that event have one draw of rates and one to four
  starts each. Outside the tests, complete supports of eight and twenty
  kept a common rhythm at a spread of fifteen percent and lost part of
  it at thirty, and the three emitters of the ring of six were still
  changing their spacing after 3000 events.
- The [groups](#floor-rule-levels) are complete, of equal units and
  started more than a quarter turn apart, with one start per support. The
  bound of Proposition 19 exceeded the spread by factors of two to ten,
  and unequal rates inside a group are not bounded. The nested node was
  executed with a supplied history of form and a supplied destabilizer.
  The child related to its parent ran with a declared conductance, a
  declared rate and no floor.
- The [phase](#floor-rule-phase) is stated for units that share their
  sink form, floor and raised form. The dilation that commits a move of
  phase, the phase of a sink and the switched off writes of Coupling are
  supplied. A consensus over several neighbors can carry a unit past
  its floor or above its raised form by a small share of a turn. The
  outcomes of a pair under a step of phase have two couplings and two
  starts, and no support beyond a pair was followed over a long run.
- The [floor on pressure](#floor-rule-pressure-floor) was run at
  `rho = 1/2`, with three starts per support and one draw of rates.
  Propositions 23 and 24 prove that emitting together attracts inside
  its window and where the alternation stops attracting. That every
  start beyond the critical share reaches the window is observed, for a
  pair. The move that carries a written pressure into form is supplied.
  The domains on supports of unequal units have one start each, and the
  rule for Coherence and Dissonance was followed on a pair at one
  coupling, in the exact model alone. The conductance law and the
  holding event under this floor were run on a pair, at one rate of the
  law, and the gain above which a relation holds two unequal units is
  bracketed and not derived. The relations created under this floor were
  run at conductances of 0.05 and 0.3, with one draw of rates and the
  starts stated. That a tree of equal units reaches one emission is the
  premise of the third statement of Proposition 28 and is observed. That
  unequal rates complete the tree is observed on three media.
- The [cycle](#floor-rule-cycle) was run at `rho = 1/2` with the
  registered factor, at couplings of 0.1 and 0.3, with one to three starts
  per support. Its gate is read on the cycle of a unit alone and not on
  its coupled fall. The propagation and the noise of the registered
  Dissonance are switched off. The cycle excludes the other events of the
  law, and in the exchange of capacity the law executes Coherence without
  carrying its write into form. The star at a coupling of 0.1 was followed
  for 3000 events in the tests and for 12,000 outside them. No bound on
  the number of events at one instant is proved.
