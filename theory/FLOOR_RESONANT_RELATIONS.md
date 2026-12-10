# Relations that follow resonance in the floor rule set

This chapter belongs to the [floor rule set](FLOOR_EMISSION_ORGANIZATION.md),
whose [ledger](EMERGENCE_LEDGER.md) tracks its stages. The set is not
canonical, and neither is the rule stated here. Each statement is marked
as proved, as solved or observed on a model at stated parameters, or as
open.

The founding document gives the weight of a relation as the resonance of
its two nodes ([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-complete-reading-of-the-founding-document)). In the set the
[conductance law](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-conductance-law) follows the difference of
two forms and starves the relation of two units that emit together, and a
relation that Coupling [creates](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-assembly) is never removed.
This chapter states a rule under which a relation follows the resonance of
its two units and proves what it does to a pair. It runs under the floor
on pressure, at the [adopted ratio](FLOOR_PRESSURE.md#floor-rule-derived-ratio) unless
stated. The [tests](../tests/operators/test_floor_resonant_relation.py) use
an [exact model](../tests/operators/_floor_resonant_relation_model.py).
A pair comes first. A [criterion and a declared sweep](#floor-rule-resonant-criterion)
on supports follow, and then the [research law](#floor-rule-resonant-engine),
the [share of a step](#floor-rule-resonant-share) and whether a domain is
[one unit](#floor-rule-resonant-domains).

<a id="floor-rule-resonant-relations"></a>
## The rule, and a pair

**The rule.** The registered phase affinity of two units is one minus the
angle between them over half a turn: one at equal angles, one half at the
bound of U3 and zero at half a turn. The weight of their resonance is that
affinity above the bound, over what it can gain inside it:
`w = max(0, 1 - 4 Delta)` for an angle of `Delta` turns. After the
emissions of an instant every relation with a unit that emitted is
rewritten once,

$$k' = (1-\varepsilon)\,k + \varepsilon\,\kappa\,w(\Delta) ,$$

with `Delta` read on the forms before any rise of that instant. A unit
that a rewritten relation brings to its level emits in a further wave of
the same instant.

The rule supplies four things: the full conductance `kappa` of two units
at equal angles, the share `epsilon` of a step, the linear form of the
weight, and the medium of pairs that can be related. Its events are those
of the registered Emission and its weight is read from the registered
affinity. Its write is a declared contract of the research law: no
registered operator rewrites or removes a relation. The frame is that of
weights that change at the threshold events of their two units, with a
weight that strengthens like with like. The rule is the law of adaptive
phase oscillators, in which a weight relaxes at a rate of its own toward a
function of the phase difference, read at the emissions of its two units
and not continuously
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-sources-added-on-2026-12-04)).

**Proposition 32 (a pair whose relation follows its resonance).** Take two
units with unit sink conductances, the rates `a` and `(1 - delta) a` and a
relation under the rule. Write `c = 1 - rho` and `L = f - s`.

1. If the pair emits together at every emission with a constant relation
   `k`, then `k = kappa w(Delta*)`. Here `Delta* = ln(1 + D*/(L + k D*))/T`
   is the angle between the two units at their joint emissions, `D*` is
   the difference of [Proposition 26](FLOOR_PRESSURE.md#floor-rule-pressure-floor) for a
   held relation `k`, and `D*` fits the window `k X/(1 + 2k)`. The share
   `epsilon` does not enter.
2. For equal units that state is `k = kappa`, with equal forms. While two
   units stand outside the quarter turn at their emissions, their relation
   is multiplied by `1 - epsilon` at each of them.
3. To first order in `delta`, `Delta* = delta/(1 - c^(1+2k))`. The relation
   at rest then solves `k = kappa (1 - 4 delta/(1 - c^(1+2k)))`, and no
   state of rest exists unless `delta < (1 - c^(1+2 kappa))/4`, which is
   less than a quarter.

*Proof.* A relation that the rewriting leaves unchanged satisfies
`k = (1 - epsilon) k + epsilon kappa w`, which is `k = kappa w` for every
`epsilon > 0`. With a constant relation the pair is that of Proposition
26, whose joint emissions repeat exactly when the difference of its fixed
point fits the window. The faster unit then stands at its level, at the
height `L + k D*` above the sink, and the slower one `D*` above it, which
gives the angle. For equal units the difference of a joint emission
contracts every cycle, by Proposition 23, so the angle tends to zero and
the weight to one. Outside the quarter turn the weight is zero. For the
third statement, over one cycle the difference is multiplied by
`c^(1+2k)` and gains `delta L T` to first order, so
`D* = delta L T/(1 - c^(1+2k))`, and the angle is `D*/(L T)` to that order.
A positive weight asks an angle below a quarter, and `k` is at most
`kappa`.

The state of rest is solved exactly from the linear flow of the pair.

| Full conductance `kappa` | 0.1 | 0.3 | 0.9 |
| --- | --- | --- | --- |
| Relation at rest for slowdowns of 0.02, 0.05 and 0.1 | 0.089, 0.072, none | 0.277, 0.237, 0.154 | 0.863, 0.801, 0.672 |
| Largest slowdown with a state of rest | 0.065 | 0.116 | 0.168 |
| Relation at that edge, and its weight | 0.063 and 0.63 | 0.119 and 0.40 | near 0.24 and 0.27 |
| Slowdown that a held relation of `kappa` holds | 0.099 | 0.250 | 0.512 |
| Largest slowdown with a state of rest at a sink ratio of one half | 0.046 | 0.087 | 0.132 |

At the first two full conductances the branch ends where the difference of
a joint emission fills the window. At 0.9 it ends before, with that
difference at about three quarters of the window, where the equation of
the first statement loses its solution. The first-order
relation of the third statement lies below the exact one, by 7 percent at
a slowdown of 0.05 and by 13 at 0.1 for a full conductance of 0.3.

**Observed on the exact model.**

| Case | Outcome |
| --- | --- |
| Equal units without a relation, one just risen and the other at 0.05 to 0.9 of a turn; `kappa` of 0.1 and 0.3, `epsilon` of 1, 0.3 and 0.1 | Inside the quarter turn the relation grows to `kappa` and the pair emits together, after 0 to 47 events. Outside it no relation is ever written and the offset is kept. |
| Equal units with a relation of `kappa = 0.3`, 0.4 of a turn apart | At `epsilon = 1` the relation is removed at the first emission. At 0.3 and 0.1 it lasts long enough to bring the two together, and ends at `kappa`. Half a turn apart it is lost at every step tried. |
| Unequal units started together at the full relation; three pairs of `kappa` and slowdown, `epsilon` of 1, 0.3 and 0.1 | The relation ends at its state of rest within `1e-7`, and every emission is joint. |
| Slowdowns of 0.97 and 1.05 of the largest one, `kappa` of 0.1 and 0.3 | Below, held. Above, the pair no longer emits together at every emission, the slower unit emits less often, and the relation comes and goes between nothing and a share of `kappa`. |

The tests hold three of the six combinations of the first row, and the
whole of the others.

**What this decides.**

- **A threshold of resonance.** The founding document couples two nodes
  whose frequencies differ by less than a threshold. Under the rule that
  threshold is derived from the full conductance: a relation that follows
  resonance weakens as its two units differ, and so it holds a third to
  two thirds of the slowdown that a held relation of its full conductance
  holds. For a pair alone it lies below a quarter, the bound of U3 read as
  a difference of rates.
- **Creation, weakening and removal are one rule.** Two unrelated units
  inside the quarter turn become related, a relation between unequal
  units rests below its full conductance, and a relation between units
  that stay outside the quarter turn is removed.
- **The share of a step is a memory.** It does not move the state of rest.
  It decides how long a relation outlasts a loss of resonance, and with it
  from how far apart two related units still come together.
- **Not proved.** That the pair reaches its state of rest is observed.

<a id="floor-rule-resonant-criterion"></a>
## An organization under the rule, and a declared sweep

R3 asks when a group of units is one organization, and the same one over
time, and that it persist under declared perturbations. This subsection
states that criterion for the rule, proves what a state of rest is, and
declares a sweep on supports. The declaration was written before any run
of the rule on a support. Each run is made once, and a run that fails stays
failed: no horizon is enlarged afterwards.

**The criterion.** At an event the rule reads the weight of every pair of
the medium with a unit that emitted. The pair *resonates* at that reading
when its weight is positive: its two units stand inside the quarter turn.

- **Organization.** Over a window of events, the resonant pairs are the
  pairs that were read and that resonated at every reading. The
  organization of the window is the graph of those pairs on the units. A
  *domain* is a connected part of it with more than one unit. A unit in no
  resonant pair is alone.
- **Identity.** Two windows hold the same organization when their resonant
  pairs are the same.
- **Persistence.** An organization is *viable* when two consecutive windows
  hold it. It *returns* from a perturbation when a later window holds it
  again.

The criterion reads what the rule reads, at the events of the registered
Emission. Its only number is the bound of U3, and it uses no diagnostic.
Viability along the path that the law follows is the weaker notion of the
[reading on persistence](FLOOR_BIBLIOGRAPHIC_METHODS.md#methods-on-record-for-the-processes-of-the-floor-rule-set),
and return under a declared class of perturbations stands for the stronger
one. A domain is the cluster of an adaptive network: units related inside
and not between, with a rhythm of their own
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-sources-added-on-2026-12-04)).

**Proposition 33 (states of rest of a set).** Take units with unit sink
conductances under the rule.

1. If the relations stay constant, each of them equals `kappa w` at each of
   its readings, whatever the share `epsilon`. A state in which the
   relations stay constant is therefore a state of the rule at every share.
2. Let units of one rate `a`, with no relation to a unit outside them, emit
   as one at every emission, in a state that repeats from one emission to
   the next. Then their forms are equal, every pair of the medium among
   them has the relation `kappa`, and their period is that of a unit alone.
3. Let `n` units stand at one form and emit together, and let one more unit
   stand `D` above them, related to each of them at the conductance `k`.
   Let no other relation join two different forms. Their emission opens
   that unit at once exactly when `D <= n k X / (1 + (n + 1) k)`.

*Proof.* A relation that a reading leaves unchanged satisfies
`k = (1 - epsilon) k + epsilon kappa w`, which is `k = kappa w` for every
positive share. For the second statement measure forms from the sink and
let `u` hold them after a joint emission, and `P` be the time to the next.
With constant relations the flow is linear, `dh/dt = -a K h`, where `K` is
the identity plus the weighted Laplacian of the relations. The state
repeats when `u = exp(-a P K) u + X 1`. `K` keeps the vector of ones and
its eigenvalues are at least one, so the only solution has every form at
`X / (1 - exp(-a P))`. The angles between the units are then zero, their
weights are one, and the first statement gives `kappa`. With equal forms
the relations leave the outflow of every unit, which reaches its level at
the floor of a unit alone. For the third statement write `L = f - s`. The
outflow of each emitter is its height less `k D`, so the emitters reach
their level at the height `L + k D`. The outflow of the last unit is then
`L + (1 + (n + 1) k) D`, and the `n` rises lower it by `n k X`.

With one emitter the third statement is the window of Proposition 23. With
many emitters the window tends to a whole boost: a unit related to a group
that emits together is opened from further behind than a unit related to
one.

**Common to every run.** The exact model of the rule under the floor on
pressure, at the adopted ratio, with sink conductances of one. A run lasts
600 events per unit, in six windows of 100 events per unit, and its
organization is that of the last window. Full conductances `kappa` of 0.1
and 0.3, and shares `epsilon` of 1, 0.3 and 0.1.

- **Media.** Complete media of 12 and of 24 units, a ring of 12, and a
  random medium of degree three with 20.
- **Rates.** Stepping rates, evenly spaced from 1 down to `1 - S` in the
  order of the units, for `S` of 0, 0.1, 0.3 and 0.6. Drawn rates
  `1 + spread u`, with `u` uniform in `[-1, 1]`, for spreads of 0.05, 0.15
  and 0.3 and the seeds 72 and 73.
- **Starts.** Forms drawn between 0.02 and 0.98 of a boost above the floor,
  with the seeds 0, 1 and 2 and no relation. A fourth start takes the forms
  of seed 0 with every pair of the medium at `kappa`.
- **Perturbations.** They are applied at the end of each run from seed 0
  without relations that ends viable with a domain, and the run then goes
  on for 300 events per unit. The unit perturbed is the slowest of the
  largest domain. A kick raises its form by `0.4 X`. A loss sets its
  relations to zero. Foreign relations set to `kappa` every pair of the
  medium that does not resonate.

That is 960 runs, and at most three perturbed runs for each of 240.

| Regularity | Runs | Criterion |
| --- | --- | --- |
| F. From no relation an organization forms and is viable | The three starts without relations | The last two windows hold the same organization. A cell of medium, `kappa`, `epsilon` and rates holds when its three starts do. Recorded: whether every relation moved by less than `1e-6 kappa` over the last window, and whether each domain emits as one in it. |
| G. The rule joins neither everything nor nothing | Unequal rates, by medium | It fails by everything on a medium where every such run ends in one domain of all its units. It fails by nothing where no such run ends with a domain. |
| H1. Domains are bands of rates | Complete media, unequal rates, viable runs | No unit outside a domain has a rate between two rates of that domain. |
| H2. The rates decide, and not the start | Unequal rates | The four starts end in the same domains. |
| H3. The share does not choose | Every run | The three shares end in the same domains, from the same start. |
| H4. A relation asks close rates | Unequal rates, viable runs | No resonant pair joins two units whose rates differ by a quarter or more of the rate of the fastest unit of their domain. |
| I. An organization returns | The perturbed runs | The last window of the perturbed run holds the organization that the run had before. Recorded for each perturbation, with what the others become. |

**The three outcomes of the program.** Every unit in one domain at any
spread is the failure of G by everything, and no relation kept is its
failure by nothing. The third, an organization that follows the scale and
the rate of the rule alone, holds on a medium where at each `kappa` and
`epsilon` every set of unequal rates ends in the same domains, read as
places in the order of rates.

**Stated before the sweep.**

- For a pair alone the largest slowdown with a state of rest is 0.065 at a
  full conductance of 0.1 and 0.116 at 0.3 (Proposition 32).
- By the second statement and the criterion, a state of rest of equal units
  on a complete medium has at most four domains, a quarter turn or more
  apart, each with equal forms and relations at `kappa`. Expected: the runs
  of equal units reach such a state, and the start decides which.
- Expected: H1 holds. Domains of unequal rhythm keep meeting, so H2 is
  expected to hold as well. The alternative is several stable organizations
  for one set of rates, which adaptive networks show
  ([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-sources-added-on-2026-12-04)).
- Expected from the third statement: on the complete media a domain holds a
  wider slowdown than a pair alone, and a wider one among 24 units than
  among 12.
- H4 is derived for a pair alone. On a support it is expected, and not
  derived: a train of units, each inside the quarter turn of the next, can
  join units that stand further apart.
- Not known: whether G fails by everything on the dense media, where such
  trains can form, and whether H3 holds, since the share decided from how
  far apart two equal units came together.

**Solved while the sweep ran, before its outcome was read.** With held
relations, the state in which a set emits as one is the fixed point of a
linear map, and it is solved without running a model. Start from full
relations, solve that state, rewrite each relation to `kappa w` of its
solved angle, and repeat until the relations stay. The result is a state
of rest of the rule with every unit of the medium in one domain, or the
rounds stop where a unit is no longer opened. A state of rest that these
rounds do not reach is not found. For stepping rates the largest stepping
with such a state is:

| Medium | `kappa = 0.1` | `kappa = 0.3` |
| --- | --- | --- |
| A pair | 0.065 | 0.116 |
| Complete media of 3, 6, 12 and 24 units | 0.107, 0.175, 0.247 and 0.315 | 0.168, 0.260, 0.327 and 0.485 |
| A ring and a path of 12 | 0.102 and 0.093 | 0.221 and 0.221 |

The pair gives the values of Proposition 32. Four statements follow, made
before the outcome of the sweep was read.

- The rule does not join everything: at a stepping of 0.6 no medium of the
  grid has such a state. One domain of all units is expected at a stepping
  of 0.1 on every medium, at 0.3 on the complete medium of 24, and at 0.3
  on that of 12 for `kappa = 0.3` alone.
- The slowdown that one domain holds grows with its size on a complete
  medium, by a factor of four to five from a pair to 24 units.
- H4 is expected to fail on the complete media. At the edge of the complete
  medium of 24 with `kappa = 0.3` the fastest and the slowest unit keep a
  relation of a quarter of `kappa`, and their rates differ by 0.485 of the
  faster. In a dense domain the angle between two units is smaller than
  their difference of rates.
- At some edges the least relation is zero: the domain is a train whose
  ends stand a third of a turn apart or more and are unrelated. That is the
  case of the complete media of 12 and 24 units with `kappa = 0.1`, and of
  the complete medium of 6 and the ring with `kappa = 0.3`.

**Outcome.** The whole grid ran once: 960 runs and 557 perturbed runs, none
broken. The [module](../tests/operators/_floor_resonant_relation_sweep.py)
owns the grid, repeats it and reads the regularities. The
[tests](../tests/operators/test_floor_resonant_relation_sweep.py) hold the
proposition, the solved states and four cells. The spreads are called
narrow for a stepping of 0.1 and the draws at 0.05, middle for 0.3 and
0.15, and wide for 0.6 and 0.3.

| Regularity | Outcome |
| --- | --- |
| F | Held in 205 cells of 240. Of the 720 runs without relations 657 are viable and 707 end with a domain: 215 of 216 are viable at the narrow spreads, 195 at the middle ones, 181 at the wide ones and 66 of 72 for equal units. Every domain emits as one in 604. No relation moves in 345, of which 12 are at the wide spreads. |
| G | **Held** on the four media. With unequal rates the runs end in one domain of all units in 108, 162, 44 and 56 of 216, on the complete media of 12 and 24, the ring and the random medium, and without a domain in 7, 4, 6 and none. |
| H1 | Held in 408 viable runs of 413. **Failed** in one cell of four runs: at the widest stepping on the medium of 24, with `kappa = 0.1` and a share of 0.1, the two slowest units emit once for every two emissions of the twelve fastest and resonate with that band. A fifth run leaves one unit out of its band. |
| H2 | **Failed in part.** The four starts end in the same domains in 169 cells of 216: 67 of 72 at the narrow spreads, 59 at the middle ones and 43 at the wide ones. |
| H3 | **Failed.** The three shares end in the same domains in 174 cells of 320: 83 of 96 at the narrow spreads, 53 at the middle ones, 22 at the wide ones and 16 of 32 for equal units. |
| H4 | **Failed on the complete media**, as solved. A resonant pair joins two units whose rates differ by a quarter or more in 24 viable runs of 199 on the medium of 12 and in 92 of 204 on that of 24, by up to 0.45. It held in all 367 runs on the ring and the random medium. |
| I | With unequal rates the organization returned from the kick in 186 runs of 193, from the loss in 178 of 193 and from the foreign relations in 86 of 104. Of the 40 that did not, 27 ended in another viable organization. Equal units returned from the kick in 16 runs of 23, from the loss in 22 and from the foreign relations in 4 of 21. |

None of the three outcomes of the program holds on any medium. The rule
joins neither everything nor nothing, and on each medium the domains change
with the set of rates at a fixed `kappa` and `epsilon`.

**Against the solved states.** A medium, a `kappa` and a set of unequal
rates make 72 cells. The solution finds a state of rest with every unit in
one domain in 32 of them and none in 40. Where it finds one, 369 runs of
384 end in one domain of all units, at rest and emitting as one, and a
test compares one of them with the solved relations within `1e-8`. Where
it finds none, 479 runs of 480 end otherwise. The one that does not is a
train on the medium of 24, from full relations at a share of 0.1: all
units in one domain that does not emit as one. The four statements made
before the outcome was read held, the failure of H4 among them, with one
exception. On the ring with `kappa = 0.1` the stepping of 0.1 lies at the
edge of the solved state, and four runs of twelve ended in two domains.

**Equal units.** In 92 runs of 96 the units settle in domains at rest with
relations at `kappa`, and the units of two domains that the medium joins
stand a quarter turn apart or more. There are one or two domains on the
complete media and up to four on the ring, and the start decides. Four
runs on the complete media did not settle within the horizon.

**Read after the sweep, and no declared regularity.**

- The widest slowdown inside a domain that emits as one is 0.22 and 0.30
  on the complete medium of 12, for `kappa` of 0.1 and 0.3, and 0.30 and
  0.45 on that of 24. It is 0.10 and 0.19 on the ring and 0.10 and 0.22 on
  the random medium. A pair alone holds 0.065 and 0.116.
- In 113 of the 648 runs of unequal rates without relations a domain does
  not emit as one: its units resonate at every reading and emit at
  different rhythms. They are 21 on the complete media and 92 on the ring
  and the random medium.
- Where several domains emit as one with different rhythms, the counts of
  their emissions stand in a ratio of whole numbers up to twelve in 39
  runs of 261.
- The same solution was applied band by band, from the fastest unit down,
  before the runs of the medium of 24 were read. It gave the sizes of the
  domains in none of the 48 runs there in which it expected several, and
  in 37 of 108 on the medium of 12. Domains of unequal rhythm act on each
  other, and the solution of one alone does not give them.
- Solved apart from the grid, and held by no test: on complete media of 48
  and 96 units the largest stepping that one domain holds is 0.39 and 0.56
  for `kappa = 0.1`, and 0.67 and 0.82 for `kappa = 0.3`.

**What the sweep decides.**

- **An organization under the rule is a set of domains, and a domain is a
  band of rates.** The rule reads angles at emissions and never a rate. On
  the complete media a domain holds the units of consecutive rates in 408
  viable runs of 413. In the four runs of one cell a band at half the
  rhythm resonates with the fast one.
- **One domain forms where its state of rest exists.** That state is solved
  without a run, and the runs reach it from the four starts and at the
  three shares in 369 cases of 384.
- **The slowdown that a domain holds is not a constant of the rule.** It
  grows with the size of the domain on a complete medium, from 0.065 for a
  pair to 0.31 for 24 units at `kappa = 0.1`, and the same solution gives
  0.56 for 96. It stays between 0.1 and 0.2 on the media of low degree. Under the capacity of the set the full
  conductance of a unit to its domain is `kappa` times the number of its
  relations, and that product is the scale that the rule supplies. On a
  complete medium large enough one domain would hold a given spread.
- **Close rates are not what a relation asks.** In a dense domain the angle
  between two units is smaller than their difference of rates, and units
  whose rates differ by 0.45 keep a relation.
- **Beyond the hold of one domain the organization is not unique.** The
  same rates end in different viable organizations by the start and by the
  share. A slow share keeps wider domains and trains, and from no relation
  it can stop at two domains where a faster one reaches the single one.
- **Persistence is observed, and not proved.** An organization of unequal
  units is viable in nine runs of ten, and it returns from a kick and from
  the loss of the relations of a unit in more than nine of ten. One of
  equal units is neutral: a foreign relation merges its domains.

<a id="floor-rule-resonant-engine"></a>
## The rule in the research law

`run_floor_resonance` executes the rule. Every event runs through
`run_floor_emission` with the floor on pressure, so each emission is the
registered Emission (AL) under the live grammar of the graph, with
rejections raised. When the first units of an instant stand at their
levels, and before any of them rises, the law writes the stored phase of
every unit from the angle of its form. After the Emission stages it reads
the weight of each pair of the medium with a unit that emitted, from the
registered phase affinity of the two stored phases, and writes the
conductance. A pair whose conductance reaches zero stops being a relation,
and the capacity of a unit keeps its ratio to its total conductance. A unit
that a rewritten relation brings to its level emits in a further event at
the same time, which the law counts in the same instant.

Seven runs
[agree with the exact model](../tests/operators/test_floor_resonant_relation_engine.py)
in their instants, in the units that emit and in every conductance after
every instant. They are four pairs, a complete medium of four equal units,
a complete medium of five unequal units, and a ring of six unequal units
that starts fully related at a share of one, where relations are removed.
The times agree within `1e-7` and the conductances within `2e-6`, the error
that the flow of the research law carries through the angle that is read.
An eighth run ends at the conductance of rest of Proposition 32.

**What the law executes.** One registered operator, Emission, and one
registered reading, the phase affinity. The write of a conductance is a
rule of the law. The registered Coupling (UM) does not execute. Its stage
creates a relation only toward an isolated unit or between two components
of the support, and it writes no relation that exists, so it cannot carry
a rule that weakens a relation or relates two units of one component. A
unit that already emitted at an instant and stands at its level again
emits in a new instant at the same time, once no unit that has not
emitted there stands at its level. The runs are short: a step of the
engine law costs a few milliseconds, and the exact model carries the
sweep.

<a id="floor-rule-resonant-share"></a>
## The share of a step

Two regularities of the sweep failed: beyond the slowdown that one domain
holds, the start and the share of a step choose among several viable
organizations. A state of rest does not contain the share, so the share
acts only where relations move. This section derives the law that a small
share follows, solves it for a pair, and declares a sweep of the rule on a
pair over the share and then a check on a support. Each declaration was
written before any of its runs.
The [tests](../tests/operators/test_floor_resonant_share.py) use a
[module](../tests/operators/_floor_resonant_share.py) that owns the grid.

**The rule among rules of its kind**
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-sources-added-later-on-2026-12-04)).
A step of the rule is proportional to the distance of the relation from
its goal. Rules of that kind leave weights at intermediate values, and
rules whose step ignores the weight drive them to their bounds, where they
freeze. The rule pairs each emission with the last emission of the other
unit, because it reads the angle of that unit. For weights that integrate
a function of the phase difference slowly, between two bounds, identical
oscillators end in clusters whose sizes the start decides, and the spread
of the frequencies enters together with the rate of the weights.

**Proposition 34 (a relation is a mean of the weights that it read).** Let
a relation be read `n` times, with the weights `w_1` to `w_n`.

1. The relation is

   $$k_n=(1-\varepsilon)^n k_0+\varepsilon\,\kappa\sum_{m=1}^{n}(1-\varepsilon)^{\,n-m}\,w_m .$$

   It is `kappa` times a mean of the weights that it read, in which a
   reading `j` steps back counts `(1 - epsilon)^j`, plus what is left of
   its start.
2. While it reads the weight zero, a relation is multiplied by
   `1 - epsilon` at each reading.
3. Let the weights repeat every `p` readings, with the mean `W`. The
   relation that repeats with them stays within `kappa epsilon p / 2` of
   `kappa W`.
4. An angle that sweeps the turn evenly reads the mean weight `1/4`, the
   bound of U3 as a share of a turn.

*Proof.* The first statement is the rule applied `n` times, and the second
is its case of zero weights. For the third, the relation that repeats is
`kappa` times the sum of `q_r w_(n-r)` over the last `p` readings, with
`q_r = epsilon (1 - epsilon)^r / (1 - (1 - epsilon)^p)`. The `q_r` add up
to one and decrease, and `1/p` lies between the largest and the least, so
each differs from `1/p` by at most `q_0 - q_(p-1)`, which is at most
`epsilon`. The weights lie between zero and one, so the sum differs from
`W` by at most half the sum of those differences. For the fourth, the mean
of `max(0, 1 - 4 |Delta|)` over a turn is `1/4`.

**The averaged law.** By the third statement, a share that is small
against one over the readings of a period of the motion leaves each
relation at `kappa` times the mean weight that it reads. That mean is the
one that the motion gives with the relations held. A state of the averaged
law is a set of relations `k = kappa W(k)`, where `W(k)` is the mean
weight read while `k` is held. A state of rest is one. A state in which
two units pass each other is another, where it exists, and by the fourth
statement its relation is near a quarter of `kappa`.

By the second statement a relation forgets a stretch outside the quarter
turn when `epsilon` times the readings of that stretch is large. Two units
whose rhythms differ by `d` pass each other every `1/d` turns, with about
`1/d` readings outside the quarter turn. A share acts as slow when it is
small against `d`, and as fast when it is large against it.

**Solved for a pair.** The mean weight `W(k)` was measured on a pair with a
held relation, at a share of zero, on twenty relations from 0.02 to 1 of
`kappa` and over 4000 events. No rule runs there.

| | `kappa = 0.1` | `kappa = 0.3` |
| --- | --- | --- |
| Mean weight read without a relation, at slowdowns of 0.02 to 0.2 | 0.22 to 0.25 | 0.22 to 0.25 |
| Slowdowns at which no drifting state exists | up to 0.035 | up to 0.07 |
| Slowdowns with a drifting state, and its relation over `kappa` | from 0.04: 0.26, falling to 0.20 at a slowdown of 0.1 | from 0.085: 0.21, falling to 0.15 at 0.2 |
| Largest slowdown with a state of rest (Proposition 32) | 0.065 | 0.116 |

At a slowdown of 0.08 with `kappa = 0.3` the grid does not decide. Between
the two edges the averaged law has two states for one pair: the state of
rest, with a relation of 0.75 to 0.66 of `kappa` at `kappa = 0.1` and of
0.58 to 0.44 at 0.3, and a drifting state with a relation near a fifth of
`kappa`, too weak to hold the pair together.

**Common to every run of the pair.** The exact model of the rule, at the
adopted ratio, with sink conductances of one and the rates 1 and
`1 - delta`. A run lasts `300 / epsilon + 3000` events and is read over its
last 2000. The pair is *together* when both units emit at every one of
them, and it *drifts* otherwise.

- **Slowdowns.** With `kappa = 0.1`: 0.02, 0.03, 0.045, 0.055, 0.06 and
  0.08. With `kappa = 0.3`: 0.04, 0.07, 0.09, 0.10, 0.11 and 0.14. For
  each, two lie below the edge of the drifting state, three between the
  two edges and one beyond the state of rest.
- **Shares.** 1, 0.3, 0.1, 0.03 and 0.01.
- **Starts.** Without a relation, with the faster unit just risen and the
  slower one 0.1, 0.3, 0.5, 0.7 or 0.9 of a turn along its fall. A sixth
  start has both units just risen and the relation at `kappa`.

That is 360 runs. A share *selects* at a slowdown when its six starts end
alike.

**Stated before the runs.**

- Below the edge of the drifting state the pair ends together from every
  start, at every share.
- Between the two edges, a share of one ends together from every start. At
  the shares of 0.03 and 0.01 the pair ends together from the start
  together and drifts from the five starts without a relation: the start
  decides. At a share of 0.01 the mean relation of the drifting pair lies
  within 0.03 of `kappa` of the drifting state of the averaged law.
- Beyond the state of rest the pair drifts from every start, at every
  share.
- The shares of 0.3 and 0.1 between the two edges are not predicted. The
  change is expected where the share is of the order of the slowdown.

**Outcome on a pair.** The grid ran once: 360 runs. Each cell counts the
runs that end together.

| Slowdowns | Share of 1 | 0.3 | 0.1 | 0.03 | 0.01 |
| --- | --- | --- | --- | --- | --- |
| Below the edge of the drifting state: four, 24 runs a share | 24 | 24 | 24 | 24 | 24 |
| Between the two edges: six, 36 runs a share | 36 | 36 | 26 | 6 | 6 |
| Beyond the state of rest: two, 12 runs a share | 0 | 0 | 0 | 0 | 0 |

Every statement made before the runs held. The 230 runs that end together
stand at the state of rest of Proposition 32 within `1e-6`. Between the
edges the shares of 0.03 and 0.01 end together from the start together
alone. The mean relation of a drifting pair lies within 0.005 of `kappa`
of the drifting state of the averaged law at a share of 0.01, within 0.022
at 0.03 and within 0.044 at 0.1.

Of the two shares that were not predicted, 0.3 ends together from every
start between the edges, as a share of one does. At 0.1 the six starts end
alike at four slowdowns of six, and the start decides at the one nearest
the state of rest for each `kappa`.

**What the pair decides.**

- **A slow share follows the averaged law.** Its drifting state, solved
  from held relations, is met within 0.005 of `kappa`.
- **A slow share does not select.** Between the two edges the averaged law
  has two states, and the start decides which one a slow share reaches. A
  fast share selects there: it reaches the state of rest from every start,
  because the relation of two units that come close rises at once.
- **The change lies where the share is of the order of the slowdown.** It
  lies between shares of 0.03 and 0.3 for slowdowns of 0.045 to 0.11.
- **Outside that range of slowdowns every share ends alike**: together
  below the edge of the drifting state, and drifting beyond the state of
  rest.

**A support at a slow share, declared before its runs.** The complete
medium of 12 units of the first sweep, with `kappa` of 0.1 and 0.3 and
shares of 0.03 and 0.01. The rates are its stepping rates of 0.3 and 0.6
and its draws of seed 72 at spreads of 0.15 and 0.3, from its four starts.
A run lasts 1200 events per unit, in twelve windows of 100 events per unit,
and its organization is that of the last window, by the same criterion.
The relations are averaged over that window. They are then held at those
means for three more windows, and the mean weights are read over the last
two. That is 64 runs.

| Regularity | Criterion |
| --- | --- |
| J1. The averaged law holds on a support | At a share of 0.01, for every pair of the medium, the mean relation lies within 0.05 of `kappa` of `kappa` times the mean weight read with the means held. Recorded at 0.03. |
| J2. Units that pass each other keep a relation | Where some pair of the medium does not resonate, the mean relation of such pairs lies between 0.1 and 0.3 of `kappa`. |
| J3. The start decides | The four starts end in the same domains. |
| J4. A slow share keeps more units in domains | At the stepping of 0.6 and the spread of 0.3, the domains of a run hold at least as many units as those of the run of the first sweep at a share of one, with the same `kappa`, rates and start. |

**Stated before these runs.**

- J1 is expected to hold. For a pair the difference was 0.001 at a share
  of 0.01 and 0.013 at 0.03.
- J2 is expected to hold, by the fourth statement of Proposition 34 and
  the drifting state of a pair.
- J3 is expected to fail at the stepping of 0.6 and the spread of 0.3, as
  it did at the faster shares, and to hold at the two others for
  `kappa = 0.3`, where one domain of all units has a state of rest.
- J4 is expected to hold. A unit that passes a domain of `m` units keeps a
  relation near a quarter of `kappa` with each, and by the third statement
  of Proposition 33 it is then opened from inside a window that grows with
  `m`. A share of one leaves it no relation outside the quarter turn.

**Outcome on the support.** The 64 runs ran once. Every domain is a band of
rates in all of them, and 60 are viable.

| Regularity | Outcome |
| --- | --- |
| J1 | **Failed in part.** At a share of 0.01 the difference lies within 0.05 of `kappa` in 29 runs of 32, and at 0.03 in 28. The largest is 0.10. The runs outside belong to the stepping of 0.6 with `kappa = 0.3`, where a domain does not emit as one, and to one run that is not viable. |
| J2 | Held in all 48 runs with such pairs: their mean relation is 0.15 to 0.22 of `kappa`. Some of those pairs keep none: the mean is over all of them. |
| J3 | **Held in 9 cells of 16**: in 5 of 8 at a share of 0.01 and in 4 at 0.03. The share of one of the first sweep ends alike in 6 of the same 8 cells. |
| J4 | Held in all 32 runs, with more units in domains in 24 of them. |

Of the statements made before these runs, those on J2 and J4 held. J1 was
expected to hold and failed in three runs of 32 at a share of 0.01. J3
held at the middle spreads for `kappa = 0.3` and failed at the two wide
spreads for `kappa = 0.1`, as stated. It was expected to fail at every
wide cell, and with `kappa = 0.3` the four starts ended alike at the spread
of 0.3 at both shares and at the stepping of 0.6 at a share of 0.01: in
two domains of seven and five units, where the share of one keeps two
domains of five, or three units.

**What the share decides.**

- **The share is the memory of a relation, and a slow share follows an
  averaged law.** A relation is a mean of the weights that it read. With a
  small share it is `kappa` times the mean weight that the motion gives
  with the relations held. A pair meets that law within 0.005 of `kappa`,
  and the complete medium of 12 within 0.05 in 29 runs of 32. It is not met
  where a domain does not emit as one.
- **Units that pass each other keep a relation under a slow share.** It is
  near a fifth of `kappa` for a pair and 0.15 to 0.22 of `kappa` on the
  medium of 12, where an even sweep of the turn would give a quarter. A
  share of one leaves them none between two passages.
- **No share makes the organization independent of its start.** For a pair
  between its two edges a fast share reaches the state of rest from every
  start and a slow one keeps the pair apart from a start apart. On the
  medium of 12 the four starts end alike in 6, 4 and 5 cells of 8 at
  shares of 1, 0.03 and 0.01. Beyond the slowdown that one domain holds,
  the rule leaves the organization to its history, and the share changes
  which sets of rates have one outcome.
- **A slow share keeps more units in domains.** At the wide spreads its
  domains hold at least as many units as those of a share of one, in all
  32 runs. A unit that keeps a weak relation with every unit of a domain
  is opened from inside a wide window.
- **The share stays supplied.** Nothing in the set fixes it. What is
  derived is the scale against which it acts: the difference of the
  rhythms of the units that pass each other.

<a id="floor-rule-resonant-levels"></a>
## Two domains as two units

Beyond the slowdown that one domain holds, the organization is a set of
domains. This section takes the first step on whether a domain is a unit
of the same law. It proves that it is for domains of equal units, and it
solves the slowdown between two bands that one domain holds. Domains whose
units differ in rate, and what several domains keep among themselves, are
treated in the [section that follows](#floor-rule-resonant-domains), with
the works on states of several clusters.

**Proposition 35 (two domains of equal units are two units of the same
law).** Let every unit of a set `A` of `a` units of rate `r_A` be related
to every unit of a set `B` of `b` units of rate `r_B`, under the rule and
with unit sink conductances. Let the forms be equal inside `A` and inside
`B`, and the relations between `A` and `B` be equal.

1. They stay equal.
2. The two sets follow the law of two units with the sink conductances `a`
   and `b` and the rates `r_A / a` and `r_B / b`. Their one relation `K` is
   the sum of the relations between `A` and `B`, and it follows the rule
   with the full conductance `a b kappa`.
3. Whatever the forms inside two sets that each emit as one, the sum of
   the relations between them follows the rule with `kappa` times the sum
   of the weights of their pairs as its goal.

*Proof.* The row of a unit of `A` reads its own form, the sink, the forms
of `B` through equal relations, and the forms of `A` through differences
that are zero. Two units of `A` with equal forms have equal rows and equal
outflows, so they emit together, and the rule reads the same two angles
for every pair between `A` and `B`. For the second statement write `k` for
a relation between the two sets and `K = a b k`. The row of a unit of `A`
is `r_A [(s - x_A) + b k (x_B - x_A)]`, which is
`(r_A / a) [a (s - x_A) + K (x_B - x_A)]`. Its outflow is one part in `a`
of `a (x_A - s) + K (x_A - x_B)`, and its level one part in `a` of `a L`.
An emission of `B` lowers that outflow by `b k X`, one part in `a` of
`K X`. The rule multiplied by `a b` is the rule for `K` with `a b kappa`.
The third statement is the rule added over the pairs, which are read at
the same instants because each set emits as one.

Inside a set the relations rest at `kappa` and drop out of the rows. The
[tests](../tests/operators/test_floor_resonant_relation_sweep.py) run the
units and the two reduced units side by side. On three pairs of bands of 2
to 7 units the events, the forms and the summed relation agree within
`1e-10` over 120 events.

**The slowdown between two bands that one domain holds.** A band of `a`
units of rate one and a band of `b` units of rate `1 - delta` rest in one
domain up to a slowdown that the solution of a set at rest gives without a
run.

| Bands, the fast one first | `kappa = 0.1` | `kappa = 0.3` |
| --- | --- | --- |
| 1 and 1 | 0.065 | 0.116 |
| 2 and 2, 3 and 3, 6 and 6, 12 and 12 | 0.096, 0.116, 0.149 and 0.189 | 0.149, 0.168, 0.235 and 0.381 |
| 5 and 1, 11 and 1 | 0.129 and 0.151 | 0.164 and 0.215 |
| 1 and 5, 1 and 11 | 0.071 and 0.080 | 0.154 and 0.207 |
| 5 and 7, 7 and 5 | 0.147 and 0.150 | 0.239 and 0.231 |

The tests hold the first column for bands of 1, 3 and 6 units and for the
two bands of 5 and 1.

**What this decides.**

- **A domain of equal units is a unit of the same law.** Its sink
  conductance is the number of its units, and its rate is the rate of one
  unit over that number. The rule between two such domains is the rule
  between two units, with a full conductance multiplied by the product of
  their sizes.
- **A larger fast band holds a slow unit, and one fast unit hardly holds a
  slow band.** With `kappa = 0.1` five fast units hold one unit slower by
  0.129, and one fast unit holds five that are slower by 0.071, where a
  pair holds 0.065.
- **Read against the first sweep, after it.** With drawn rates at a spread
  of 0.15 the twelve units ended in a fast band of five and a slow band of
  seven for `kappa = 0.1`, and in one domain for `kappa = 0.3`. The fastest
  units of the two bands differ by 0.16, between the 0.147 and the 0.239
  that bands of five and seven equal units hold. The bands of the sweep
  hold unequal units, so this is a reading and no test.
- **Carried on below.** A domain of unequal units, whose units stand at
  different angles, and what several domains keep among themselves are the
  subject of the [next section](#floor-rule-resonant-domains).

<a id="floor-rule-resonant-domains"></a>
## A domain as one unit, and several domains

Three of the works on states of several clusters were added and read
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-works-on-states-of-several-clusters)).
They treat identical phase oscillators whose weights relax toward a sine
of the phase difference, and their method has three steps. A state of
several clusters is built from states of one cluster. The weight between
two clusters is solved from the motion assumed for them: it swings around
the mean of the adaptation function, which is zero there, with an
amplitude near the rate of the weights over the difference of the two
frequencies, so two clusters uncouple when their frequencies differ. The
frequencies then follow from a closed system of equations, in which the
frequency of a cluster changes with its size: clusters of different sizes
appear, and two clusters of one size are unstable in the case that is
proved. A cluster inside a state of several is a state of one cluster with
the rate of its weights divided by its share of the units.

This section carries that method to the rule. Two things differ from the
start. The weight of the rule has a mean of a quarter over a turn, and not
zero, so two domains that pass each other stay related
([Proposition 34](#floor-rule-resonant-share)). And the rhythm of a domain
of equal units is that of one unit, whatever its size
([Proposition 33](#floor-rule-resonant-criterion)): the rhythms of domains
follow from their rates and not from their sizes. The works treat
identical units only. What the differences of rate inside a domain add is
derived here. The fourth work, which describes clusters of unequal
oscillators by a few variables, is
[not at hand](FLOOR_BIBLIOGRAPHIC_METHODS.md#references-that-the-gaps-name-and-that-are-not-at-hand).
The [tests](../tests/operators/test_floor_domain_units.py) use a
[module](../tests/operators/_floor_domain_units.py) that owns the
reduction and the grid.

**Proposition 36 (a domain as one unit).** Take a set `A` of `a` units
with unit sink conductances and the rates `r_i`, under the floor on
pressure. Let `r_A` be the rate at which their inverse rates add,
`1 / r_A = sum 1 / r_i`, and `x_A = r_A sum x_i / r_i` the form in which
every unit counts by its inverse rate.

1. `x_A` falls at `r_A` times the sum of the outflows of the units of `A`.
   No relation inside `A` enters that sum. An instant at which every unit
   of `A` emits raises `x_A` by one boost.
2. With equal forms inside `A` that sum is the outflow of one unit with
   the sink conductance `a`, the form `x_A` and, with each unit outside,
   the sum of the relations of the units of `A` with it. With unequal
   forms it differs from that outflow by the sum over the units of `A` of
   `c_i (x_i - x_A)`, where `c_i` is one plus the relations of the unit
   with the outside.
3. Let `A` emit as one at an instant at which no other unit emits and
   whose rewriting leaves the relations inside `A` unchanged. The sum of
   its outflows is then `a L + E` with `0 <= E <= X S`, where `S` is the
   sum of the relations inside `A`. `E` is zero when its units reach their
   level together.

*Proof.* The row of a unit is `dx_i/dt = -r_i O_i`, with `O_i` its
outflow, so `sum x_i / r_i` falls at the sum of the outflows. A relation
inside `A` adds `k (x_i - x_j)` to one outflow and `k (x_j - x_i)` to the
other. Every unit rises by `X`, and `x_A` by `r_A X sum 1 / r_i`. For the
second statement write `x_i = x_A + (x_i - x_A)` in the sink terms and in
the relations with the outside. For the third, the units that open the
instant stand at their level. Every other unit of `A` emits in a wave of
that instant, opened by the rises of units of `A` that emitted before it.
Each such rise lowers its outflow by `X` times its relation with that
unit, so its outflow lay at most `X` times the sum of those relations
above `L`. Each relation inside `A` is counted at most once.

Since `sum (x_i - x_A) / r_i` is zero, the difference of the second
statement is a product of the differences of the forms inside `A` and of
the differences among the `c_i r_i`. To first order in the differences
inside a domain its flow is therefore that of one unit, and what those
differences add is the excess `E` alone: the domain emits before its
reduced unit would. For equal units both vanish, which extends
[Proposition 35](#floor-rule-resonant-levels) to any number of domains of
equal units.

**The level of a domain as a unit.** A unit of sink conductance `a` and
rate `r_A` falls alone at `a r_A`, the harmonic mean of the rates of the
domain. With a level `L'` its period is `ln(1 + X / L') / (a r_A)`. The
state in which a domain rests alone is
[solved without a run](#floor-rule-resonant-criterion) and gives its
period `P`. The reduced unit has that period at the level
`L_A = X / (exp(a r_A P) - 1)`, which is the sink ratio
`1 - exp(-a r_A P)` in place of the adopted one. Solved for domains of
stepping rates on a complete medium:

| Domain alone | Rhythm over the harmonic mean of its rates | Rhythm over its fastest rate | Level over that of a unit | Sink ratio as a unit |
| --- | --- | --- | --- | --- |
| `kappa = 0.1`: 5 units stepping by 0.1, 12 by 0.2, 24 by 0.3 | 1.053, 1.112 and 1.183 | 0.999, 0.996 and 0.994 | 1.084, 1.179 and 1.293 | 0.613, 0.593 and 0.571 |
| `kappa = 0.3`: 5 units stepping by 0.1, 12 by 0.2, 12 by 0.3, 24 by 0.3 | 1.049, 1.096, 1.164 and 1.139 | 0.996, 0.981, 0.977 and 0.957 | 1.078, 1.153, 1.262 and 1.223 | 0.614, 0.599, 0.577 and 0.584 |

The adopted ratio is 0.632. In these states the excess of the third
statement gives the same level within one part in 200, and it lies below
its bound.

**Proposition 37 (a unit among units that pass it).** Take a unit of sink
conductance `g` that falls alone at the rate `r`, with the period
`T_0 = ln(1 + m) / r`, where `m = X / L = rho / (1 - rho)`.

1. Related at the conductance `k` to a form that is held, at any level, it
   has the period `T(q) = ln(1 + (1 + q) m) / ((1 + q) r)`, with
   `q = k / g`. That period decreases as `q` grows.
2. To first order in `q` its rhythm is that of the unit alone times
   `1 + c q`, with `c = 1 - rho / ln(1 / (1 - rho))`. At the adopted ratio
   `c = 1/e`.
3. Let the unit be related at held conductances to units whose emissions
   keep no ratio with its own. To first order in those conductances its
   mean rhythm is that of the second statement, with `q` the sum of the
   conductances over `g`.

*Proof.* With the other form held at `y`, the outflow of the unit is
`(g + k)(x - x*)`, where `x*` is the mean of `s` and `y` weighted by `g`
and `k`. It falls at `(1 + q) r`, from `g L + (g + k) X` after a rise to
`g L`, and `y` has left the statement. The derivative of `ln(1 + u m) / u`
has the sign of `u m / (1 + u m) - ln(1 + u m)`, which is negative, and at
`u = 1` it gives the second statement, since `m / (1 + m) = rho`. For the
third, the relations add `k_j (x - x_j(t))` to the outflow of the unit,
and to first order the time of an emission changes linearly with those
terms, in which the forms `x_j(t)` enter linearly. Where the emissions of
`j` keep no ratio with those of the unit, the stage of `j` at the start of
a cycle of the unit sweeps its turn evenly. The mean of the change over
the cycles is then the change under the mean of `x_j` over its turn, which
is a held form.

The third statement is an estimate to first order and carries no bound.
On the exact model, for a pair with rates in the golden ratio and a held
relation of 0.01, 0.02, 0.04 and 0.08, the rhythm of each unit rises by
0.36, 0.36, 0.35 and 0.34 times the relation, and the two units keep no
ratio. The first statement gives 0.368 to 0.365. With rates in a ratio
of whole numbers the two units keep one: seven emissions for ten at rates
of 1 and 0.7 with a relation of 0.02, and one for two at rates of 1 and
0.55 with a relation of 0.2, where the slower unit runs below its rhythm
alone.

**What the two propositions give, before any run.**

- **A domain of unequal units runs at the rhythm of its fastest units,
  and not at its capacity.** Its rate as a unit is the harmonic mean of
  its rates. Its rhythm at rest lies 5 to 18 percent above it in the
  states solved, within 0.6 percent of its fastest rate for `kappa = 0.1`
  and within 4.3 for 0.3. The identity of capacity and rhythm, which
  fixes the sink ratio of a unit alone, does not hold for a domain of
  unequal units: as a unit it has a level of its own, above that of a
  unit, and a lower sink ratio.
- **A unit, or a domain, runs faster among units that pass it than
  alone**, by about `1/e` of its relations with them over its sink
  conductance. For a domain of `a` units on a complete medium of `N`
  under a slow share that is `kappa (N - a) / e` times the mean weight
  that it reads with the others, near a fifth to a quarter.
- **Sizes enter through the relations, and not through the rhythm of a
  domain alone.** In the works the frequency of a cluster follows from
  its own size. Here a domain is moved by the size of what passes it.

**The two reduced laws.** A *part* is a set of units that share every
emission: a band that emits as one, or a unit that shares all its
emissions with no other. Both laws give a part the sink conductance, the
rate, the form and the relations of the first two statements of
Proposition 36, and rewrite a relation between two parts by the rule, with
`kappa` times the sum of the weights of the pairs of their units as its
goal.

- The **bare** law takes the part as a unit of the set. It emits at the
  level of a unit, and its units stand at the angle of its form.
- The **shaped** law gives a part of several units the state in which it
  rests alone. It emits at the level `L_A`. Its units stand at the angles
  that they have in that state where its form passes the same value.

For parts of equal units the two laws are one, and by Proposition 35 they
are exact.

**The criterion and the grid, declared before any run.** The exact model
of the rule under the floor on pressure, at the adopted ratio, with sink
conductances of one.

- **Media.** The complete media of 12 and of 24 units.
- **Rule.** Full conductances `kappa` of 0.1 and 0.3, and shares of 1, 0.1
  and 0.01.
- **Rates.** Stepping rates down to 0.3 and 0.6 below the fastest, and
  drawn rates at spreads of 0.15 and 0.3 with the seeds 72 and 73.
- **Starts.** The forms of seeds 0 and 1 of the
  [first sweep](#floor-rule-resonant-criterion), without relations.
- **Horizon.** 1200 events per unit, in twelve windows, and then a
  *stretch* of 300 events per unit, in three windows, which is recorded.

That is 144 runs. The parts of a run are read on its twelfth window. A run
is *in scope* when its last two windows before the stretch hold the same
organization, it has more than one part, one of its parts has several
units, and every part emits as one at each of its emissions of the
stretch. At the opening of the stretch the exact state is reduced to the
forms and the summed relations of the parts, and each reduced law runs
from it over the time of the stretch. Three readings are taken on the
stretch, in the exact run and in each reduced one.

- The *rhythm* of a part is the number of its emissions less one, over the
  time from its first to its last.
- Two parts *keep a ratio* when the order of their emissions, the joint
  ones included, repeats with a period of at most 24 emissions, over three
  periods or more. The ratio counts the emissions of each in one period.
- The *relation* of two parts is the mean in time of the sum of the
  relations between their units, over `kappa` times the number of those
  pairs.

| Regularity | Criterion |
| --- | --- |
| K1. The reduced law gives the rhythms | The rhythm of every part lies within 0.01 of its rhythm in the exact run, as a share of it. |
| K2. The reduced law gives the ratios | The pairs of parts that keep a ratio, and their ratios, are those of the exact run. |
| K3. The reduced law gives the relations | The relation of every two parts lies within 0.05 of that of the exact run. |
| K4. A part among others is faster than alone | In the exact run, every part with a rhythm alone that keeps no ratio with another part has at least that rhythm. The rhythm alone of a unit is its rate, and that of a part of several units the rhythm of the state in which it rests alone, where the solution finds one. |

A reduced law *gives the organization of several domains* when K1 and K2
hold together in at least nine runs of ten in scope. The shaped law
applies to a run where every part of several units has a state of rest
alone, and the other runs are counted. The three outcomes of the program
are then: the bare law gives it, so a domain is a unit of the same law;
the bare law does not and the shaped law does, so it fails by what the
differences inside a domain account for; or neither does.

Recorded with no criterion: each count by share; the largest error of a
rhythm in each run; the excess of Proposition 36 measured at the emissions
of each part; the rise of each part that keeps no ratio over its rhythm
alone, against the estimate of Proposition 37 with the relations that the
exact run read; the runs with two parts of several units of one size; for
the domains of the first criterion, the first window from which each is
held for good; and whether the organization stays the same over the
stretch.

**Stated before the runs.**

- On parts of equal units both laws repeat the exact model. Three cases of
  two to four bands were run at shares of 1, 0.3 and 0.05 over 400 events:
  the emissions agree within `1e-9` in time. A shaped unit alone has the
  period of its domain within `1e-8` in three domains, and so has the
  exact model of that domain alone.
- The bare law is expected to fail K1 in more than nine runs of ten in
  scope. Its unit runs at the harmonic mean of the rates of its part, and
  the part runs above it by the excess of the table.
- The shaped law has the rhythm of each part alone by construction. It is
  expected to hold K1 in most runs at the share of 0.01, where the
  relations between parts stay near their mean. At the shares of 1 and
  0.1 a relation between two parts comes and goes with their passages,
  and the outcome is not known.
- K2 is not known for either law.
- K3 is expected to hold for both laws between parts that keep no ratio:
  two units that sweep the turn evenly read a mean weight of a quarter
  whatever the angles inside their parts.
- K4 is expected to hold at the share of 0.01, with rises near the
  estimate. It is not known at the share of one.
- Two domains of one size are expected to occur: the
  [check at a slow share](#floor-rule-resonant-share) ended in two domains
  of five units. No order of formation by size is expected, since nothing
  ties the rhythm of a domain to its size.

After the declaration was written, one run outside the grid checked that a
run, its two reduced runs and the readings work end to end: a full
conductance of 0.2, a share of 0.5, a stepping of 0.45 and the start of
seed 7. Nothing was changed after it.

**Outcome.** The grid ran once: 144 runs, none broken, 137 viable. In 58
every unit emits as one, in 7 no two units share their emissions, and 79
hold several parts with one of several units. Of those, 71 are in scope:
seven are not viable, and in one a part does not emit as one over the
stretch. A run in scope holds 2 to 10 parts, of which one to four have
several units, 2 to 19 each. In 59 of them the parts of several units are
the domains of the [first criterion](#floor-rule-resonant-criterion). The
period of a kept ratio counts instants: an instant at which both parts
emit counts once.

| Regularity | Bare law, 71 runs | Shaped law, 60 runs |
| --- | --- | --- |
| K1. Rhythms within 0.01 | 0 | 20 |
| K2. The ratios of the exact run | 26 | 27 |
| K3. Relations within 0.05 | 25 | 37 |
| K1 and K2 together | 0 | 17 |
| Largest error of a rhythm in a run: its median and its largest | 0.111 and 0.263 | 0.029 and 0.166 |

In 11 runs in scope a part of several units has no state of rest alone,
and the shaped law has no run. K4 held for all 281 parts with a rhythm
alone: the 218 that keep no ratio and the 63 that keep one. The
[module](../tests/operators/_floor_domain_units.py) repeats the grid and
reads these counts, and the
[tests](../tests/operators/test_floor_domain_units.py) hold the two
propositions, the reduction on parts of equal units, three cells and the
relations of a unit outside with each unit of a part in one of them.

**Neither law gives the organization of several domains**, which is the
third outcome of the program. The bare law gives no rhythm in any run. The
shaped law gives the rhythms and the ratios together in 17 runs of 60,
where the declared verdict asks nine of ten.

| Shaped law: runs with K1, by medium and `kappa` | Share of 1 | 0.1 | 0.01 |
| --- | --- | --- | --- |
| Medium of 12, `kappa = 0.1` | 0 of 5 | 8 of 9 | 10 of 10 |
| Medium of 12, `kappa = 0.3` | 0 of 6 | 0 of 4 | 0 of 4 |
| Medium of 24, `kappa = 0.1` | 0 of 2 | 0 of 4 | 2 of 4 |
| Medium of 24, `kappa = 0.3` | none in scope | 0 of 6 | 0 of 6 |

Of the statements made before the runs:

- The bare law failed K1 in all 71 runs, as stated. Its parts of several
  units run 6 to 8 percent below those of the exact run in the median, and
  up to 26.
- The shaped law was expected to hold K1 in most runs at the share of
  0.01. It held in 12 of 24, all but two on the medium of 12 with
  `kappa = 0.1`. That statement failed.
- K3 was expected to hold for both laws between parts that keep no ratio.
  It held in 385 pairs of 442 for the shaped law and in 345 of 593 for the
  bare one. It failed for the bare law.
- K4 held at every share, where it was stated for the share of 0.01 alone.
- Two parts of several units of one size occur in 9 runs. Of 104 pairs of
  domains of different sizes, 81 are held for good from the same window,
  the larger first in 4 and the smaller first in 19.

**Read after the grid, and no declared regularity.**

- **Relations.** Two parts keep a relation of 0.29, 0.25 and 0.20 of their
  full conductance in the median, at shares of 1, 0.1 and 0.01, between
  0.04 and 0.83.
- **Rhythms.** A unit alone that keeps no ratio runs 35, 34 and 16 percent
  above its rate in the median, at the three shares, which is 1.24, 1.10
  and 1.04 times the estimate of Proposition 37 with the relations that
  the run read. A part of several units that keeps no ratio runs 4 to 5
  percent above its rhythm alone: 1.17 and 0.92 times its estimate at the
  shares of 0.1 and 0.01, and 0.38 times at a share of one.
- **The level of a part moves.** The excess of Proposition 36 measured at
  the emissions of a part of several units is 3.1, 1.4 and 1.6 times its
  excess at rest alone in the median, at the three shares, and up to 43
  times.
- **A part can be held from outside.** The parts without a state of rest
  alone hold 3 to 12 units whose rates differ by 0.12 to 0.29, more than
  the solution finds that they hold alone. One is a part of nine units
  among three units alone, on the medium of 12 with `kappa = 0.1`.
- **Ratios.** Of 649 pairs of parts, 56 keep a ratio, in 27 runs: 40
  between two parts of several units, 12 between such a part and a unit
  alone, and 4 between two units alone. Four keep two for one, three keep
  three for two and six keep seven for five. Of the others, 21 stand one
  emission apart, from five for four to twenty-one for twenty. The four of
  two for one are bands of two or three units that emit once for two
  emissions of a band of eleven or twelve, and that resonate with it at
  every reading: one domain of the first criterion that holds two rhythms.
  The shaped law repeats 4 of the 39 ratios of its runs and adds 21, of
  which 18 are one for one. The bare law repeats none of the 56 and adds
  70. K2 holds for neither law in any run that keeps a ratio.
- **Formation.** Of the 231 domains of the 144 runs, 16 are held for good
  from the first window, 184 from the second and 31 later.
- **What is outside a part is related unequally to its units.** Three
  cells of the grid were run again with the mean in time of every
  relation. At a share of 0.01, between two parts of five and of seven
  units with `kappa = 0.1`, the relations of the units of one part with
  the other part differ by a factor of 1.4, the largest for the unit
  nearest to the other part in rate. At a share of one they differ by 2.3
  to 6.6. A unit alone below a part of nine units keeps 0.09 of the full
  conductance with the fastest unit of the part and 0.58 with the slowest.

**What this decides.**

- **A domain of unequal units is not a unit of the same law.** Taken as
  one, it is slow by the excess of its rhythm over the harmonic mean of
  its rates, in every run.
- **With a level and a shape of its own it is a unit where what is outside
  weighs little.** On the medium of 12 with `kappa = 0.1` the shaped law
  gives the rhythms in 18 runs of 19 at the shares of 0.1 and 0.01. It
  gives none at a share of one or with `kappa = 0.3`, and two of eight on
  the medium of 24 with `kappa = 0.1` at those two shares. Its error grows
  with the relations of a part with its outside, to 17 percent.
- **What a domain does and no unit does.** Its level moves with what
  surrounds it. It can hold units that it does not hold alone. It can hold
  two rhythms, one at half the other. At a share of one it rises by 0.38
  of the estimate for a unit with its summed relations, where a unit alone
  rises by 1.24 of its own. Neither reduced law gives a ratio of whole
  numbers between two parts.
- **The reason is in what the rule reads.** The rule reads each unit at
  the angle of its form on the free fall of a unit alone. For a unit alone
  that angle is the stage of its cycle. Units that emit as one stand at
  different angles, up to 0.38 of a turn in the states solved for the
  table of levels, so a unit outside is related differently to each unit
  of a domain, by the factors measured above. The `c_i` of Proposition 36
  then differ across the domain, and the difference of its second
  statement is of first order: what is outside reads the inside of a
  domain, and a unit has no inside. The fastest units, which set the pace
  of a domain, are the least related to what is slower than it.
- **What several domains keep among themselves.** A relation near a fifth
  to three tenths of their full conductance, and so a rhythm above the one
  that each has alone. In one pair of twelve they keep a ratio of whole
  numbers. They do not uncouple, their sizes need not differ and they do
  not form in an order of size, unlike the clusters of the works read.
- **Limits.** Complete media, one horizon and two starts. The shape of a
  part is the state that the rounds of the solution reach. The estimate of
  Proposition 37 carries no bound.
- **Open.** Units that emit as one share the stage of their cycle of
  emissions, the time since their last emission over their period. A rule
  that read that stage would relate a unit outside equally to every unit
  of a domain, and inside a domain at rest every relation would be full.
  Solved for such relations: a complete medium of 2, 3, 6, 12 and 24 units
  then holds a stepping of 0.10, 0.18, 0.36, 0.55 and 0.73 with
  `kappa = 0.1`, and of 0.25, 0.40, 0.63, 0.80 and 0.90 with 0.3, one and
  a half to two and a half times what it holds under the rule. Whether
  such a rule makes a domain a unit, and what organization it leaves on a
  dense medium, is taken up in the
  [chapter on memory](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-stage).
