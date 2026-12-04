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
on supports follow, and then the [research law](#floor-rule-resonant-engine).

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
a rule that weakens a relation or relates two units of one component. An
event at the same time that includes a unit which already emitted there
opens a new instant. The runs are short: a step of the engine law costs a
few milliseconds, and the exact model carries the sweep.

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
not treated: the works on states of several clusters are
[not at hand](FLOOR_BIBLIOGRAPHIC_METHODS.md#references-that-the-gaps-name-and-that-are-not-at-hand).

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
- **Not done.** A domain of unequal units, whose units stand at different
  angles, and the ratios of whole numbers that the rhythms of several
  domains keep.
