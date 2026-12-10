# Memory and the remaining operators in the floor rule set

This chapter belongs to the [floor rule set](FLOOR_EMISSION_ORGANIZATION.md),
whose [ledger](EMERGENCE_LEDGER.md) tracks its stages. The set is not
canonical, and neither is any rule stated here. Each statement is marked
as proved, as solved or observed on a model at stated parameters, or as
open.

The set left three registered operators outside, Mutation (ZHIR),
Recursivity (REMESH) and Self-organization (THOL), and it keeps no history
of form ([account](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-operator-account)).
The owner decided on 2026-12-05 that those three operators and memory are
developed, implemented and integrated next, and that the work may explore
how to fulfil their functions without being limited by their original
formalization, which belongs to the first intuitions of the paradigm. The
function of each operator is therefore what the work holds to. Its
registered stage is a starting point, and a contract that departs from it
is allowed when it is declared, justified by a result and tested, and
when it says what it changes. This chapter holds that work. It begins
with what each of the three is in the founding document and in the
engine, and where the results of the set now ask for it. That part is a
reading that orders the work, and it is no result. The first step is
[memory](#floor-rule-stage).

<a id="floor-rule-memory-reading"></a>
## The three operators, and where the set asks for them

The founding document states a function for each glyph, with its
conditions of activation and a formal expression
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-three-operators-left-outside-in-the-founding-document)).
The engine registers a stage for each, which the set executed under live
grammar and for which it found no role
([executed](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-remaining-operators)).
The last column names the result of the set that now asks for the
operator.

| Operator | In the founding document | Registered stage | Asked for by |
| --- | --- | --- | --- |
| Self-organization (THOL) | The coherence matrix of a node changes while its form is kept. A network changes its topology when the coherence of its nodes changes, with no external agent. | Writes pressure from the acceleration of form in its history, with form, capacity and phase held. Its public path can nest a node. | The [rule of resonant relations](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-relations) rewrites relations and leaves every form, and no registered operator carries that write. In a set whose pressure is computed from forms and relations, a write of pressure with the form held is a change of relations. |
| Mutation (ZHIR) | A finite change of form at a constant frequency. Among its conditions: a forced resonance between disparate nodes. Without Self-organization after it, it is dysfunctional. | Translates the stored phase, admitted by a rise of form in its history. | A unit that another opens before the end of its own cycle: its stage jumps to the start of a cycle. In the set a translation of phase is a jump of form along its fall at a constant capacity ([phase](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-phase)). |
| Recursivity (REMESH) | A structure that repeats or activates itself at other scales without losing its pattern: a reiterated self-organization. It activates the structural memory of the field. | An advisory. Its network action mixes a form with two of its own past values. | The second level. A domain of unequal units is [not a unit](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-domains) under the rule as it reads, so the law of units does not repeat for domains. And the memory that the stage of a unit needs. |
| Memory | The memory of the field belongs to Recursivity. | Three gates read a history of form: Mutation, Self-organization and the network action of Recursivity. | The stage of a unit in its own cycle of emissions, which units that emit as one share and the angle of their forms does not. |

The work goes in four steps. Each closes with an executed stage, with a
proof, or with a declared contract of a research law that states what it
changes in the registered stage.

1. **Memory.** What a unit keeps of its own emissions, the stage that
   follows from it, and the rule read on that stage. It decides whether a
   domain is then a unit of the same law. This chapter takes it first.
2. **Mutation.** The registered stage at the emissions that another unit
   forces, with the translation that the stage of the unit asks, under live
   grammar: what context the grammar asks for and what is lost without it.
3. **Self-organization.** The write of a relation as a write of pressure
   with the form held, and the nesting of a domain as a node.
4. **Recursivity.** The same law on a medium of domains, and the
   registered network action on the clock that the stage gives.

<a id="floor-rule-stage"></a>
## Memory of emissions, and the stage of a unit

The rule of resonant relations reads each unit at the angle of its form on
the free fall of a unit alone. For a unit alone that angle grows evenly in
time: it is the stage of its cycle. For a unit in a domain it is not, and
units that emit as one stand up to 0.38 of a turn apart, which is why what
is outside a domain reads its inside
([domains](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-domains)).

**The memory.** Every unit keeps two numbers: the time of its last
emission and its last *period*, the time between its last two emissions.
Its *stage* is the time since its last emission over that period. Before
its second emission the period of a unit is that of a unit alone, and
before its first its stage is the angle of its form. Nothing else is
kept, and no parameter is added.

**The rule read on the stage.** The rule is unchanged but for what it
reads: after the emissions of an instant every relation with a unit that
emitted moves by the share `epsilon` toward `kappa` times the weight of
the distance between the stages of its two units, read before any rise of
that instant. A unit that emits at the end of its kept period is read at a
whole turn. The [tests](../tests/operators/test_floor_stage_units.py) use a
[module](../tests/operators/_floor_stage_units.py) that owns the exact
model, the solution of a set at rest and the grid.

**Proposition 38 (the stage of a unit).** Take units with unit sink
conductances under the rule read on the stage.

1. Two units that emitted together at their last two emissions have one
   stage, until one of them emits without the other.
2. Let a set emit as one at every emission in a state that repeats. Every
   pair of the medium inside it then reads the weight one, and its
   relation rests at `kappa`, whatever the rates. That state is the fixed
   point of the set with full relations, which is
   [solved without a run](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-criterion),
   and it exists exactly when the units at their level open every other
   one.
3. Let a set have emitted as one at its last two emissions. A unit outside
   it reads one weight with each of its units at every reading, so the
   differences among its relations with them are multiplied by
   `1 - epsilon` at each reading. At a share of one they are equal after
   one reading.
4. With those relations equal the `c_i` of
   [Proposition 36](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-domains)
   are equal across the set. The flow of its reduced form then differs
   from that of one unit by a product of the differences of the forms and
   of the rates inside it, and the relation of two such sets follows the
   rule itself, with `kappa` times the number of their pairs.
5. A pair that emits together rests at `kappa`. It has that state exactly
   up to the slowdown that a held relation of `kappa` holds
   ([Proposition 26](FLOOR_PRESSURE.md#floor-rule-pressure-floor)).

*Proof.* The stage is a function of the last emission and of the last
period, which two units that emitted together twice share. In a state
that repeats with the period `P` every unit of the set has the kept
period `P` and emits `P` after its last emission, so it is read at a whole
turn, opened or not: the distances are zero and the weights one. A
relation that a reading leaves unchanged equals its goal, by
[Proposition 33](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-criterion).
For the third statement the relations of a unit `u` with two units of the
set are read at the same instants, those at which the set or `u` emits,
with the same goal, so their difference is multiplied by `1 - epsilon`.
For the fourth, with `c_i = c` the difference of Proposition 36 is
`c sum (x_i - x_A)`, and `sum (x_i - x_A) / r_i` is zero. Each pair between
two such sets has the goal `kappa` times one weight. The fifth statement
is the second for a pair.

Under the rule read on angles a relation between unequal units rests
below `kappa`, and a set holds less. Solved for stepping rates on a
complete medium, the largest stepping at which every unit rests in one
domain:

| Rule | `kappa` | 2, 3, 6, 12 and 24 units |
| --- | --- | --- |
| Read on the stage | 0.1 | 0.10, 0.18, 0.36, 0.55 and 0.73 |
| Read on the angle | 0.1 | 0.065, 0.107, 0.175, 0.247 and 0.315 |
| Read on the stage | 0.3 | 0.25, 0.40, 0.63, 0.80 and 0.90 |
| Read on the angle | 0.3 | 0.116, 0.168, 0.260, 0.327 and 0.485 |

With `kappa` of 0.03 and 0.05 the rule read on the stage holds 0.27 and
0.38 on 12 units, and 0.43 and 0.56 on 24. A pair holds a slowdown of
`kappa` itself at those values, to two digits.

**What the proposition gives, before any run.**

- **The stage is a memory, and it adds no parameter.** It reads the two
  last emissions of the unit.
- **A domain at rest is whole.** Every relation inside it is full,
  whatever the rates of its units, and a unit outside is related equally
  to each of its units. What the differences of rate inside a domain still
  add is its level alone
  ([Proposition 36](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-domains)).
- **A domain holds more.** One and a half to two and a half times the
  stepping that it holds under the rule read on angles. On a dense medium
  the rule may then join every unit.
- **The threshold of resonance of a pair is the tolerance of a held
  relation.** It no longer lies below a quarter.

**The two reduced laws.** As in the
[earlier grid](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-domains), a
*part* is a set of units that share every emission. Both laws give a part
the sink conductance, the rate, the form and the relations of
Proposition 36, one stage, and with another part a relation whose goal is
`kappa` times the number of their pairs times the weight of their two
stages. The *bare* law lets a part emit at the level of a unit. The
*shaped* law lets it emit at the level at which a unit of its rate has the
rhythm of the state in which the part rests alone, with full relations.

**The criterion and the grid, declared before any run.** The exact model
of the rule read on the stage, under the floor on pressure, at the adopted
ratio, with sink conductances of one.

- **Media, rates, starts and horizon.** Those of the earlier grid: the
  complete media of 12 and of 24 units, stepping rates down to 0.3 and 0.6
  below the fastest, drawn rates at spreads of 0.15 and 0.3 with the seeds
  72 and 73, the forms of seeds 0 and 1 without relations, 1200 events per
  unit in twelve windows and then a recorded stretch of 300.
- **Rule.** Shares of 1, 0.1 and 0.01. Full conductances `kappa` of 0.03,
  0.05, 0.1 and 0.3. The two weaker ones are added because the solution
  finds a state of rest of one domain of all units in 23 of the 24 cells
  of medium and rates at 0.1 and 0.3, in 8 at 0.05 and in 3 at 0.03.

That is 288 runs. Parts, scope, the reduction at the opening of the
stretch and the three readings of the stretch are those of the earlier
grid, and a part takes into its reduced run the memory of its units.

| Regularity | Criterion |
| --- | --- |
| M1. The reduced law gives the rhythms | The rhythm of every part lies within 0.01 of its rhythm in the exact run. |
| M2. The reduced law gives the ratios | The pairs of parts that keep a ratio, and their ratios, are those of the exact run. |
| M3. The reduced law gives the relations | The relation of every two parts lies within 0.05 of that of the exact run. |
| M4. The rule joins neither everything nor nothing | For a medium and a `kappa`, it fails by everything where every run ends with all units in one part, and by nothing where no run ends with a part of several units. |
| M5. The units of a part share their memory and their outside | At the opening of the stretch the units of every part hold one last emission and one period, and the relations of a unit outside a part with the units of that part differ by less than `1e-6` of `kappa`. |

A reduced law *gives the organization of several domains* when M1 and M2
hold together in at least nine runs of ten in scope. The shaped law
applies to a run where every part of several units has a state of rest
alone, and the other runs are counted. The three outcomes of the program
are then: a reduced law gives it and M4 holds at `kappa` of 0.1 and 0.3,
so a domain is a unit and the set has a second level; a reduced law gives
it and M4 fails by everything there, so the unit is bought with the
organization of a dense medium; or neither law gives it.

Recorded with no criterion: each count by share and by `kappa`; the
largest error of a rhythm in each run; the excess measured at the
emissions of each part against its excess at rest alone; the rise of each
part over its rhythm alone against the estimate of Proposition 37; the
runs that end in one part where the solution finds that state, and where
it finds none; and the parts of each run against those of the earlier
grid at `kappa` of 0.1 and 0.3.

**Stated before the runs.**

- On parts of equal units both laws repeat the exact model. Three cases of
  two to four bands were run at shares of 1, 0.3 and 0.05: the emissions
  agree within `1e-12` in time over 200 events, and in one of them the
  difference of rounding grows afterwards. A set of 5, 12 and 7 unequal
  units started together with full relations keeps them full and has the
  solved period within `1e-8`. A unit outside a set of five that emits as
  one keeps equal relations with the five at shares of 1 and 0.1. A pair
  ends together at slowdowns of 0.05 and 0.09 with `kappa = 0.1` and not
  at 0.11, and at slowdowns up to 0.2 with `kappa = 0.3` and not at 0.27.
- Two runs outside the grid checked that a run and its readings work end
  to end, at a share of 0.5 and a stepping of 0.45 on the medium of 12.
  With `kappa = 0.2` the twelve units ended in one part, where the rule
  read on angles had left a domain of six and six units alone. With
  `kappa = 0.02` no two units shared their emissions.
- M4 is expected to fail by everything at `kappa = 0.3` on both media and
  at `kappa = 0.1` on the medium of 24. On the medium of 12 with
  `kappa = 0.1` the runs of the stepping of 0.6 are expected to keep
  several parts.
- M4 is expected to hold at `kappa` of 0.03 and 0.05. A pair holds a
  slowdown near `kappa`, so where neighbouring rates differ by more no
  part may form: with `kappa = 0.03` some cells may end with no part of
  several units.
- M5 is expected to hold in every run.
- The bare law is expected to fail M1 in the runs whose parts hold unequal
  rates, as it did.
- The shaped law is expected to hold M1 in at least nine runs of ten in
  scope at the shares of 0.1 and 0.01. A unit outside adds the same amount
  to the outflow of every unit of a part, so the excess measured among
  others is expected between 0.8 and 1.25 times the excess alone in the
  median. At a share of one the outcome is not known.
- M2 is not known.

**Outcome.** The grid ran once: 288 runs, none broken, 285 viable. In 154
every unit ends in one part, in 16 no two units share their emissions, and
118 hold several parts with one of several units. Of those, 111 are in
scope: three are not viable, and in four a part does not emit as one over
the stretch. The [module](../tests/operators/_floor_stage_units.py) repeats
the grid and reads these counts, and the
[tests](../tests/operators/test_floor_stage_units.py) hold the proposition,
the solved values and three cells.

| Regularity | Bare law, 111 runs | Shaped law, 104 runs |
| --- | --- | --- |
| M1. Rhythms within 0.01 | 4 | 94 |
| M2. The ratios of the exact run | 64 | 92 |
| M3. Relations within 0.05 | 25 | 84 |
| M1 and M2 together | 4 | 86 |
| Largest error of a rhythm in a run: its median and its largest | 0.071 and 0.410 | 0.0015 and 0.026 |

In 7 runs in scope a part of several units has no state of rest alone, and
the shaped law has no run.

| M4. Runs that end in one part, in several, and with no part of several units, of 36 | `kappa = 0.03` | 0.05 | 0.1 | 0.3 |
| --- | --- | --- | --- | --- |
| Medium of 12 | 0, 28 and 8 | 6, 24 and 6 | 20, 16 and none | 34, 2 and none |
| Medium of 24 | 9, 25 and 2 | 20, 16 and none | 29, 7 and none | 36, none and none |

M4 fails by everything on the medium of 24 with `kappa = 0.3`, and holds in
the seven other cells. M5 held in all 288 runs: the units of every part
hold one memory, and the relations of a unit outside a part with its units
differ by at most `4.2e-7` of `kappa`.

**The declared verdict is not met, by a little.** The shaped law gives the
rhythms and the ratios together in 86 runs of 104, where the verdict asks
nine of ten. It gives the rhythms in 94 of 104. By share, rhythms and
ratios hold together in 6 runs of 15 at a share of one, in 40 of 44 at 0.1
and in 40 of 45 at 0.01. By the declared outcomes this is the third:
neither law gives the organization of several domains.

Of the statements made before the runs:

- M4 was expected to fail by everything at `kappa = 0.3` on both media and
  at `kappa = 0.1` on the medium of 24. It did on the medium of 24 at 0.3
  alone. In the two other cells 34 and 29 runs of 36 end in one part: the
  state of rest of one domain exists there, and a start can end elsewhere.
  That statement failed in two cells of three.
- The six runs of the stepping of 0.6 on the medium of 12 with
  `kappa = 0.1` keep several parts, as stated.
- M4 held at `kappa` of 0.03 and 0.05, with no part of several units in 8,
  6 and 2 runs of three of those cells, as stated.
- M5 held in every run, as stated.
- The bare law failed M1 in 107 runs of 111, as stated.
- The shaped law held M1 in 86 runs of 89 at the shares of 0.1 and 0.01, as
  stated, and in 8 of 15 at a share of one. The excess of a part among
  others is 1.25, 1.10 and 1.19 times its excess alone in the median, at
  the three shares, inside the stated range.

**Read after the grid, and no declared regularity.**

- **Against the rule read on angles.** On the 144 runs that the two grids
  share, with `kappa` of 0.1 and 0.3, the rule read on the stage ends in
  one part in 119 runs, where the rule read on angles did in 58. It ends
  with fewer parts in 83 runs, with the same parts in 60 and with more in
  none.
- **What a part holds.** The rates inside a part differ by up to 0.40,
  0.52, 0.60 and 0.60 of its fastest, at the four `kappa`. At the last two
  that is the whole medium at the widest stepping: a unit emits at two and
  a half times its own rhythm. Of 434 parts of several units, 426 are
  bands of rates.
- **Rhythms.** Every part with a rhythm alone runs at least as fast among
  others: 595 of 595. A part of several units that keeps no ratio rises by
  0.96, 0.95 and 0.95 of the estimate of
  [Proposition 37](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-domains)
  in the median, at the three shares, and a unit alone by 1.33, 1.04 and
  0.98. Under the rule read on angles a part rose by 0.38 of it at a share
  of one.
- **Relations.** Two parts keep a relation of 0.26, 0.24 and 0.24 of their
  full conductance in the median.
- **Ratios.** Of 2179 pairs of parts, 58 keep a ratio: three for two in 15,
  six for five and five for three in 7 each, four for three in 6 and two
  for one in 5. The shaped law repeats 34 of the 44 ratios of its runs and
  adds 6. Under the rule read on angles it repeated 4 of 39 and added 21.
- **Where the shaped law fails.** In 10 runs the error of a rhythm lies
  between 0.01 and 0.026, seven of them at a share of one. In 8 others a
  ratio differs and every rhythm lies within 0.01.
- **Sizes and formation.** Two parts of several units of one size occur
  in 24 runs. Of 219 pairs of domains of different sizes, 109 are held for
  good from the same window, the larger first in 34 and the smaller first
  in 76.

**What this decides.**

- **With a memory of its emissions a domain is whole.** Its units hold one
  stage and one memory, and what is outside is related equally to each of
  them, in every run. This is the first history that the set keeps, and
  it is two numbers for a unit.
- **A domain is then a unit with a level of its own, to one percent of its
  rhythm, in nine runs of ten.** The median error of the shaped law is
  0.15 percent, where it was 2.9 under the rule read on angles, and the
  estimate of Proposition 37 gives the rise of a part among others.
- **The declared verdict is still not met.** Rhythms and ratios hold
  together in 86 runs of 104. What is missing is a ratio of whole numbers
  in 8 runs and one to three percent of a rhythm in 10, most of them at a
  share of one.
- **Memory alone joins too much.** At a strong conductance the rule joins
  nearly every unit of a dense medium, and a part holds units that it
  forces to emit at more than twice their own rhythm. The unit is bought
  with a part of the organization.
- **What asks for Mutation.** Nothing in the set lets a unit refuse a
  rhythm that is not its own. The founding document gives that to
  Mutation, under a forced resonance between disparate nodes. It is the
  [next step](#floor-rule-mutation).
- **Limits.** Complete media, one horizon and two starts. The rule is not
  yet executed by a research law of the engine.

<a id="floor-rule-mutation"></a>
## Mutation: a unit that keeps its own rhythm

With a memory alone a unit takes any rhythm that opens it. A part then
holds units whose rates differ by 0.6, and the rule joins nearly every
unit of a dense medium at a strong conductance. The founding document
gives Mutation a change of form at a constant frequency, which comes from
within the node, and names a forced resonance between disparate nodes
among its conditions. It also couples two nodes only when their
frequencies differ by less than a threshold. This section gives Mutation
that function in the set: the event by which a unit keeps, or returns to,
its own rhythm when the rhythm that it is given lies too far from it.

**The contract.** A unit has two cycles: its own, whose period `T` is the
one that it has alone, and the kept one, whose period is the time between
its last two emissions. At each of its emissions the unit compares the
time since its last emission with `T`. If the emission comes inside a
quarter turn of the end of its own cycle, that is at `3 T / 4` or later,
the unit takes that time as its period, as before. If it comes earlier,
the unit keeps `T` as its period: it *refuses* the rhythm. A refusal by a
unit that held another period is a *break*, and it is the Mutation of the
unit. Its stage is read on the period that it holds. The gate is the
bound of U3, the one that the weight of the rule already uses, applied to
the unit and its own cycle: a unit takes the rhythm of an emission exactly
when that emission, read on its own cycle, resonates with its own. No
parameter is added.

What it changes in the registered stage. The registered Mutation
translates the stored phase by a configured amount, admitted by a rise of
form in its history and by a context of the grammar. Here no phase is
translated at the instant of the emission: both cycles of a unit start
there. What changes is the period on which the stage of the unit advances
from then on, from the kept one to its own. At the next emission of those
that forced it the unit then stands at the share `r P / tau` of a turn and
not at a whole turn, which is a translation of its stage by an amount that
follows from the two periods. The gate adds the bound of U3 on the own
cycle to the rise of form. The capacity of the unit is not touched, and
its form rises as at any emission. The context that the grammar asks of
the registered Mutation is not examined here, and the registered stage is
not executed.

**Proposition 39 (what a unit that keeps its own rhythm leaves).** Take
units with unit sink conductances under the rule read on the stage, with
the contract above, and let `tau` be the turn of a unit alone.

1. A unit that is never opened before three quarters of its own cycle
   never refuses, and the rule is that of
   [Proposition 38](#floor-rule-stage).
2. Let a set emit as one at every emission in a state that repeats, with
   the period `P`. A unit of the set of rate `r` takes that period exactly
   when `r P >= 3 tau / 4`. If every unit does, every relation inside the
   set rests at `kappa`.
3. A unit of the set with `r P < 3 tau / 4` reads the weight zero with
   every unit that takes the period, at every emission, and its relation
   with each of them is multiplied by `1 - epsilon`. A set at rest
   therefore holds no such unit: its rates lie within a quarter of its
   rhythm.

*Proof.* The first statement is the contract. For the second, the unit
emits a time `P` after its last emission, which is the share `r P / tau`
of its own cycle. If every unit takes `P`, the state is that of
Proposition 38. For the third, the unit holds its own period, so before
the rises of an emission its stage is `r P / tau`, below three quarters,
and the stage of a unit that takes the period is one. Their distance
exceeds a quarter of a turn, and the weight is zero.

Solved with the second statement, the largest stepping at which every unit
of a complete medium rests in one domain:

| `kappa` | 2, 3, 6, 12 and 24 units, with the contract | Without it |
| --- | --- | --- |
| 0.03 | 0.03, 0.06, 0.14, 0.25 and 0.26 | 0.03, 0.06, 0.14, 0.27 and 0.43 |
| 0.05 | 0.05, 0.10, 0.21, 0.26 and 0.26 | 0.05, 0.10, 0.21, 0.38 and 0.56 |
| 0.1 | 0.10, 0.18, 0.26, 0.26 and 0.27 | 0.10, 0.18, 0.36, 0.55 and 0.73 |
| 0.3 | 0.25, 0.26, 0.26, 0.27 and 0.28 | 0.25, 0.40, 0.63, 0.80 and 0.90 |

A domain holds a stepping of a quarter, and a little more because its
period is longer than that of its fastest unit alone. Of the 48 cells of
medium, `kappa` and rates of the grid, the solution finds a state of rest
of one domain in 14, all of them at the drawn rates of spread 0.15, where
it found 34 without the contract.

**The criterion and the grid, declared before any run.** The grid, the
two reduced laws, the scope and the readings of the
[grid of the stage](#floor-rule-stage), with the contract in the exact
model and in the reduced ones. A part of several units takes as its own
period the period of the state in which it rests alone. That is 288 runs.

| Regularity | Criterion |
| --- | --- |
| Z1. A part holds close rates | Over the stretch, the slowest rate of every part of several units is at least three quarters of the rhythm of that part. |
| Z2. The rule joins neither everything nor nothing | M4, for every medium and `kappa`. And no run whose rates have no solved state of rest of one domain ends in one part. |
| Z3. The reduced law gives the rhythms and the ratios | M1 and M2. A reduced law gives the organization of several domains when both hold in at least nine runs of ten in scope. |
| Z4. The units of a part share their memory and their outside | M5. |

Recorded with no criterion: the refusals and the breaks of each run,
before the stretch and over it; M3; each count by share and by `kappa`;
the parts of each run against those of the two earlier grids.

**Stated before the runs.**

- Seen on runs that start together with full relations, at a share of
  one. A pair of rates 1 and 0.8 ends together with `kappa` of 0.3 and of
  0.9, and a pair of rates 1 and 0.73 does not at either. Five units of
  stepping 0.2 with `kappa = 0.1` stay one part, with no refusal. Five
  units of stepping 0.3 end as four and one. Twelve units of stepping 0.5
  end in parts of six, five and one, in which units near three quarters of
  the rhythm of their part take and refuse it in turn while another part
  disturbs them, and the slowest unit of the part of five stands at 0.71
  of its rhythm.
- Z1 is expected to hold for the parts in which no unit refuses over the
  stretch. It is not known for the others.
- Z2 is expected to hold in every cell: the solution finds a state of
  rest of one domain at the drawn rates of spread 0.15 alone.
- Z3 is not known. The shaped law takes a part as rigid, and a part near
  the gate can lose and regain its slowest units.
- Z4 is expected to hold in the runs without a refusal over the stretch,
  and to fail in some of the others.
- The rule is expected to end in more parts than without the contract in
  every run that ended in one part and whose rates have no solved state of
  rest of one domain.

**Outcome.** The grid ran once: 288 runs, none broken, 262 viable. In 71
every unit ends in one part, in 16 no two units share their emissions, and
201 hold several parts with one of several units. Of those, 166 are in
scope: 26 are not viable, and in 9 a part does not emit as one over the
stretch. In 151 runs no unit refuses over the stretch: 62, 41, 24 and 24
runs of 72 at `kappa` of 0.03, 0.05, 0.1 and 0.3.

| Regularity | Outcome |
| --- | --- |
| Z1. A part holds close rates | Held in 207 of the 272 runs with a part of several units: in all 136 without a refusal over the stretch, and in 71 of the 136 with one. By `kappa`: 62 of 62, 60 of 66, 52 of 72 and 33 of 72. The slowest unit of a part stands as low as 0.52 of its rhythm. |
| Z2. The rule joins neither everything nor nothing | **Held.** One part in 0, 4, 12 and 12 runs of 36 on the medium of 12, and in 7, 12, 12 and 12 on that of 24, at the four `kappa`. No run ends in one part where the solution finds no state of rest of one domain. |
| Z3. The reduced law gives the rhythms and the ratios | **Not met.** The shaped law gives both in 82 runs of 159, and the rhythms in 90. The bare law gives them in 4 of 166. |
| Z4. The units of a part share their memory and their outside | Held in 185 runs of 288: in all 151 without a refusal over the stretch, and in 34 of the 137 with one. |

By the declared outcomes this is the third: Z1 fails in 65 runs, so the
contract alone does not do all that its function asks.

Of the statements made before the runs:

- Z1 held in every run without a refusal over the stretch, as stated. In
  the others, where it was not known, it held in 71 of 136.
- Z2 held in every cell, as stated.
- Z4 held in every run without a refusal over the stretch and failed in
  103 of the others, as stated.
- Every run that ended in one part without the contract, and whose rates
  have no solved state of rest of one domain, ends in more parts, as
  stated.
- Z3 was not known. In the runs in scope without a refusal the shaped law
  gives the rhythms in 58 of 62, with a median error of 0.11 percent, and
  the rhythms and the ratios in 54.

**Read after the grid, and no declared regularity.**

- **Against the rule without the contract.** One part in 71 runs, against
  154. At `kappa = 0.3` it is 24 runs of 72, against 70. The contract ends
  with more parts in 115 runs, with fewer in 4 and with the same parts in
  167.
- **Against the rule read on angles**, on the 144 runs that the grids
  share. One part in 48 runs against 58, fewer parts in 60, more in 31 and
  the same parts in 48.
- **What a part holds.** The rates inside a part differ by at most 0.25,
  0.25 and 0.26 of its fastest at `kappa` of 0.03, 0.05 and 0.1. At 0.3 six
  parts of 9 to 13 units hold 0.33 to 0.44: the slow half of the medium of
  24 at the widest stepping, below a part of eleven. All 519 parts of
  several units are bands of rates.
- **Where the shaped law holds.** At `kappa` of 0.03 and 0.05 with shares
  of 0.1 and 0.01 it gives rhythms and ratios in 57 runs of 62. Elsewhere
  it gives them in 25 of 97. It repeats 31 of the 116 ratios of its runs
  and adds 88.
- **Rhythms.** A part runs at least as fast as alone in 843 cases of 845.
  A part of several units rises by 0.69, 0.91 and 0.95 of the estimate of
  Proposition 37 at the three shares, and a unit alone by 1.30, 1.04 and
  0.98.
- **Refusals.** In the runs that do not settle a unit refuses again and
  again: up to 67971 times over one stretch. It is opened by units whose
  rhythm it refuses.

**What this decides.**

- **The contract restores the threshold of one domain.** No set of rates
  wider than a quarter ends in one part, at any conductance, where the
  rule with a memory alone joined nearly every unit.
- **At a weak conductance it leaves a clean organization.** With `kappa`
  of 0.03 and 0.05 a part holds close rates in 122 runs of 128, no unit
  refuses in 103 of 144, and a part is a unit with a level of its own in
  57 runs of 62 at the slower shares.
- **At a strong conductance a unit that refuses a rhythm is still opened
  by those that give it.** With `kappa` of 0.1 and 0.3 no unit refuses in
  48 runs of 144, and Z1 fails in 59. The clock of the unit is its own and
  its relations are not: the rule goes on giving a weight to two units
  whose stages come close, whatever the rhythms that they hold.
- **What asks for Self-organization.** The founding document says that a
  mutation without Self-organization is dysfunctional, and it calls
  resonance a shared frequency and phase. With a memory every unit holds a
  rhythm, and the write of a relation reads the stage alone. A write that
  reads both is the next step.
- **Limits.** Complete media, one horizon and two starts. The gate
  compares with the period that a unit has alone. A gate on the period
  that a unit has with its relations held would loosen as a domain grows
  denser, and it was not run.

<a id="floor-rule-self-organization"></a>
## Self-organization: a write of relations that reads rhythm and stage

A unit that refuses a rhythm keeps its own clock, and at a strong
conductance it is still opened by the units whose rhythm it refuses: the
rule gives a weight to two units whose stages come close, whatever the
periods that they hold. The founding document gives Self-organization the
change of the relations of a node while its form is kept, says that a
mutation without it is dysfunctional, and calls resonance a shared
frequency and phase. This section gives Self-organization that function in
the set: the write of a relation, with every form held, by the resonance
of its two units in rhythm and in stage.

**The contract.** After the emissions of an instant every relation with a
unit that emitted moves by the share `epsilon` toward `kappa` times the
resonance of its two units. That resonance is the weight of the distance
between their stages times the weight of the difference between the
periods that they hold: `max(0, 1 - 4 d)`, where `d` is one less the
shorter period over the longer. Both are read before the rises of the
instant. Two units that hold one period read the weight of their stages
alone, as before. Two units whose periods differ by a quarter or more
read zero, at any stage. The bound is that of U3 again, and no parameter
is added.

What it changes in the registered stage. The registered Self-organization
writes a stored pressure from the acceleration of form in its history,
with form, capacity and phase held, and its public path can nest a node.
The set stores no pressure: it computes it from forms and relations. Here
the write falls on the relations, every form is held, and its amount is
the resonance of the pair and not an acceleration. The capacity of a unit
keeps its ratio to its total conductance, as under the rule. The nesting
of a node is not part of this contract.

**Proposition 40 (what the write of a relation keeps and leaves).** Take
units under the floor on pressure and a write that changes the relation
of two units `i` and `j` by `delta`, with every form held.

1. The outflow of `i` changes by `delta (x_i - x_j)` and that of `j` by
   the opposite. The sum of the outflows of any set that holds both units
   does not change, and neither does the rate at which the form of that
   set falls, in which every unit counts by its inverse rate
   ([Proposition 36](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-domains)).
2. Under the contract a set that emits as one in a state that repeats
   holds one period, and Propositions 38 and 39 give its relations and its
   rates.
3. Two units whose held periods differ by a quarter or more have their
   relation multiplied by `1 - epsilon` at each reading. It vanishes, and
   it is not rebuilt while their periods differ so.
4. A unit that refuses the period `P` of a set, by Proposition 39, holds
   its own period, of which `P` is less than three quarters. Its relations
   with the units that hold `P` are those of the third statement.

*Proof.* The outflow of `i` holds the term `k (x_i - x_j)` and that of `j`
the term `k (x_j - x_i)`. No form moves, so nothing else changes, and the
two changes cancel in any sum that holds both. The second statement
follows from the contract for equal periods. For the third the weight of
the two periods is zero, so the goal of the relation is zero at any
stage. The fourth is the third with the periods of Proposition 39.

The write therefore moves pressure between two units and makes none, and
it completes the refusal of Mutation: the relations of a unit with those
whose rhythm it refuses are taken down at the rate of the share, and they
do not come back.

**The criterion and the grid, declared before any run.** The grid, the
reduced laws, the scope and the readings of the
[grid of the stage](#floor-rule-stage), with the gate of Mutation and the
contract above in the exact model and in the reduced ones. That is 288
runs.

| Regularity | Criterion |
| --- | --- |
| Y1. The runs settle | No unit refuses over the stretch. |
| Y2. A part holds close rates | Z1: the slowest rate of every part of several units is at least three quarters of the rhythm of that part. |
| Y3. The rule joins neither everything nor nothing | M4, for every medium and `kappa`. |
| Y4. Parts of disparate rhythm are unrelated | Two parts whose rhythms over the stretch differ by more than 0.3 of the faster keep a relation of at most 0.01 of their full conductance. |
| Y5. The reduced law gives the rhythms and the ratios | M1 and M2. A reduced law gives the organization of several domains when both hold in at least nine runs of ten in scope. |
| Y6. The units of a part share their memory and their outside | M5. |

Recorded with no criterion: the refusals of each run before the stretch;
M3; each count by share and by `kappa`; the parts of each run against
those of the three earlier grids.

**Stated before the runs.**

- Seen on runs that start together with full relations and no memory. At
  a share of one twelve units of stepping 0.5 with `kappa = 0.1` end in
  parts of five, four, two and one whose slowest units stand at 0.82 or
  more of their rhythm, with no refusal and no relation between two parts
  whose rhythms differ by more than a quarter. The two fastest parts,
  whose rhythms differ by 0.22, keep less than a hundredth of the full
  conductance. At a share of 0.1, and with `kappa = 0.3` at a stepping of 0.6,
  the units refuse 16 to 137 times early and not at all over the last
  quarter of the run. A pair of rates 1 and 0.8 with `kappa = 0.3` does
  not end together: before it has emitted together twice its two units
  hold their own periods, whose weight is 0.2.
- That last run shows what the contract costs. Two units come to hold one
  period only after they have emitted together, and until then the write
  reads their own periods. For a pair the relation that forms is
  `kappa (1 - 4 d)`. Solved while the grid ran, before its outcome was
  read: with that relation a pair holds a slowdown of 0.03, 0.04, 0.07 and
  0.13 at `kappa` of 0.03, 0.05, 0.1 and 0.3, where a full relation holds
  0.03, 0.05, 0.10 and 0.25. The last two lie just above the 0.065 and
  0.116 of the rule read on angles. Once formed, a domain holds what
  Proposition 39 gives. Parts are therefore expected smaller than
  under the gate alone, and with `kappa` of 0.03 and 0.05 some cells are
  expected to end with no part of several units: Y3 may fail by nothing
  there.
- Y1 is expected to hold in at least nine runs of ten, and Y2 in every
  run that settles.
- Y4 is expected to hold in every run at the shares of 1 and 0.1. At 0.01
  a relation loses one part in a hundred at each reading, and the outcome
  is not known.
- Y5 is not known. Y6 is expected to hold in every run that settles.

**Outcome.** The grid ran once: 288 runs, none broken, 284 viable. In 33
every unit ends in one part, in 22 no two units share their emissions, and
233 hold several parts with one of several units. Of those, 228 are in
scope: four are not viable, and in one a part does not emit as one over
the stretch.

| Regularity | Outcome |
| --- | --- |
| Y1. The runs settle | **Held.** No unit refuses over the stretch in 281 runs of 288. |
| Y2. A part holds close rates | **Held** in every run that settles: 259 of 259 with a part of several units, and in 4 of the 7 others. The rates inside a part differ by at most 0.25, 0.25, 0.26 and 0.29 of its fastest at the four `kappa`. |
| Y3. The rule joins neither everything nor nothing | **Held** in the eight cells. One part in 0, 0, 1 and 12 runs of 36 on the medium of 12, and in 0, 1, 7 and 12 on that of 24. No part of several units in 9, 8, 2 and none, and in 2, 1, none and none. |
| Y4. Parts of disparate rhythm are unrelated | **Held** in 114 of the 115 runs with such parts, which hold 1104 pairs of them. The largest relation is 0.0014 of the full conductance at a share of one and none at 0.1. The exception is a run at a share of 0.01 that does not settle. |
| Y5. The reduced law gives the rhythms and the ratios | **One run short.** The shaped law gives both in 204 runs of 227, where nine in ten are 205. It gives the rhythms in 220, with a median error of 0.03 percent. The bare law gives both in 3 runs of 228. |
| Y6. The units of a part share their memory and their outside | Held in 280 runs of 288, and in 278 of the 281 that settle. In the three others the relations of a unit outside a part with its units differ by at most `6e-5` of `kappa`. |

By the declared outcomes the runs settle with parts of close rates, and
the reduced law misses the declared nine runs of ten by one.

Of the statements made before the runs:

- Y1 held in more than nine runs of ten, and Y2 in every run that settles,
  as stated.
- Y3 was expected to fail by nothing in some cells of the two weaker
  `kappa`. It failed in none: there 20 runs of 144 end with no part of
  several units, and the others form parts.
- Y4 held in all 79 runs at the shares of 1 and 0.1, as stated, and in 35
  of 36 at 0.01, where it was not known.
- Y6 was expected in every run that settles. It fails the declared
  `1e-6` in three of them, at the share of 0.01.
- Parts were expected smaller than under the gate alone. The rule ends
  with more parts in 113 runs, with fewer in 59 and with the same parts
  in 97.

**Read after the grid, and no declared regularity.**

- **The level of a part does not move.** The excess of a part at its
  emissions among others is 1.00, 1.02 and 1.04 times its excess alone in
  the median, at the three shares. It was 1.25, 1.10 and 1.19 with a
  memory alone, and 3.1, 1.4 and 1.6 under the rule read on angles.
- **Rhythms.** A part of several units that keeps no ratio rises over its
  rhythm alone by 0.99, 1.02 and 0.99 of the estimate of
  [Proposition 37](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-domains),
  and a unit alone by 1.26, 1.07 and 1.00. The rise itself is small: 0.4,
  1.4 and 1.8 percent in the median.
- **Relations.** Two parts keep 0.02, 0.03 and 0.07 of their full
  conductance in the median, and more than a hundredth in 53 to 66 pairs
  of a hundred: parts of close rhythm stay related, and parts of
  disparate rhythm do not.
- **Ratios.** Of 3765 pairs of parts, 47 keep a ratio: five for four in
  12, six for five in 10 and eleven for nine in 6. The shaped law repeats
  35 of the 44 ratios of its runs and adds 9.
- **Where the shaped law fails.** In 7 runs a rhythm is off by more than
  one percent: by less than 1.6 percent in six of them and by 10.9 in
  one. In 16 others a ratio of whole numbers differs and every rhythm
  lies within one percent.
- **Against the earlier grids.** One part in 33 runs, against 71 with the
  gate alone and 154 with a memory alone. On the 144 runs shared with the
  grid of the rule read on angles, one part in 32 against 58, and the
  same parts in 51 runs.
- **Bands and sizes.** Of 616 parts of several units, 610 are bands of
  rates. Two parts of several units of one size occur in 49 runs.

**What this decides.**

- **Memory, Mutation and Self-organization together leave an organization
  that settles.** A unit keeps the time of its last emission and a period.
  It takes the period of an emission inside a quarter turn of the end of
  its own cycle and keeps its own beyond it. The write of a relation reads
  the periods that two units hold and their stages. Under the three, no
  unit goes on refusing in 281 runs of 288, where one did in 137 with the
  gate alone.
- **A domain is then a unit with a level of its own.** The shaped law
  gives its rhythm within one percent in 220 runs of 227, with a median
  error of 0.03 percent, at every share and conductance. Its level among
  others is its level alone, and the estimate of Proposition 37 gives its
  rise. Under the rule read on angles the same law gave the rhythms in 20
  runs of 60.
- **The declared verdict is missed by one run.** It asked the rhythms and
  the ratios of whole numbers together in nine runs of ten. What the
  reduced law misses is a ratio of high order in 16 runs.
- **Domains of disparate rhythm uncouple, and the rule still joins neither
  everything nor nothing.** A set of rates wider than a quarter never
  ends in one part, and no cell ends with no part.
- **The threshold of resonance is derived for formation and for
  persistence.** A pair forms up to a slowdown of 0.07 and 0.13 at `kappa`
  of 0.1 and 0.3, and a domain that has formed holds a quarter.
- **Two of the three operators left outside have a function that a result
  asks for.** Mutation keeps the rhythm of a unit against one beyond the
  bound of U3, and Self-organization writes the relations by the
  resonance of two units in rhythm and stage, with every form held. Both
  are rules of a research law, stated against their registered stages,
  which are not executed. Recursivity, the same law on a medium of
  domains, is the step that follows: this grid already sets the law of
  parts against that of units, and it is not yet run on a medium of its
  own.
- **Limits.** Complete media, one horizon and two starts. The gate and
  the weight of two periods use the bound of U3 and the period that a
  unit has alone. The grammar that the registered Mutation and
  Self-organization ask for is not examined.

<a id="floor-rule-recursivity"></a>
## Recursivity: the same law on a medium of domains

The three steps before set the law of parts against that of units in exact
models, from the state of a run of units. The founding document gives
Recursivity a structure that repeats at another scale without losing its
pattern, a reiterated self-organization, with the memory of the field.
This section gives Recursivity that function in the set: the *remesh* of a
medium of units into the medium of its domains, on which the same law
runs and which can be remeshed again.

**The contract.** A *medium* holds units and the pairs of them that can
relate. Each unit has a sink conductance `g`, a rate `r`, a level `L` above
its rest form, a form and a memory. Each pair has a full conductance
`kappa` and a relation. A *part* is a set of units that share every
emission of a window. The remesh of a medium by a split of its units into
parts holds one unit for each part `A`:

- its sink conductance `g_A` is the sum of those of its units, and its rate
  `r_A` is the one at which their inverse rates add;
- its form is the content of the part, in which every unit counts by its
  inverse rate
  ([Proposition 36](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-domains));
- its relation with another part is the sum of the relations between their
  units, and its full conductance with it is the sum of the full
  conductances of the pairs of the medium between them;
- its memory is the one that its units share;
- its level is the one at which a unit of its rate and sink conductance
  has, alone, the period `P_A` of the state in which the part rests alone
  with every relation inside it full:
  `L_A = X / (exp(g_A r_A P_A) - 1)`. A part of one unit keeps its level.

The remesh is refused when the units of a part hold different memories,
and when a part of several units has no such state of rest in which every
unit takes the period under the gate of Mutation.

What it changes in the registered stage. The registered Recursivity is an
advisory at a node, and its network action mixes a form with two of its
own past values
([Proposition 15](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-remaining-operators)).
The registered topological remesh, in its community mode, replaces a graph
by the graph of its communities: it finds them by a search of modularity,
gives each the mean form of its members, rebuilds the edges from distances
of form and keeps the members of each. The contract keeps that shape, a
graph replaced by the graph of its communities with their members, and
changes what fills it. The communities are given by the emissions, as the
parts. A community takes the content of its units, which is their mean
when their rates are equal, and the sums of their conductances. It carries
a rate, a level and a memory, which the registered remesh does not give,
and with them the law runs on the result. No history of form is read and
the registered topological remesh is not executed. The registered
Recursivity, an advisory, executes on the domains only with a declared
depth ([words](#floor-rule-grammar-words)). The remesh is a change of
description: it acts on no unit and selects no event.

The law takes one extension to run on a remesh: one floor for every unit
and one full conductance for every pair, where it took one of each, and a
memory at its start.

**Proposition 41 (the remesh of a medium into its domains).** Take a
medium under the floor on pressure with the memory of emissions, the gate
of Mutation and the write of Self-organization, and its remesh by a split
into parts.

1. *The remesh is a medium of the same law.* Every part has a positive
   sink conductance, rate and level, so the law runs on the remesh. The
   period that a part has alone as a unit is `P_A`, which is what the gate
   and the weight of two periods read for it. A medium with one level and
   one full conductance does not stay so: on a complete medium two parts
   of `n_A` and `n_B` units have the full conductance `kappa n_A n_B`,
   and a part of unequal units has a level of its own.
2. *The row of a part.* Between two instants the content of a part falls
   at its rate times the sum of the outflows of its units, and it rises by
   `X` when all its units emit. That sum is the outflow of the part as a
   unit of the remesh when the units of every part hold one form.
   Otherwise the two differ by terms in the distances between the forms of
   the units and the contents of their parts.
3. *Parts of equal units.* Let the units of every part have one sink
   conductance, rate, level, form and memory, and let the relation and
   the full conductance of two units of different parts depend only on
   their parts. Then the law keeps it so and every part emits as one. With
   the level of every part equal to that of its units, the run of the law
   on the remesh is the remesh of its run on the units: the same instants,
   contents, relations and memories.
4. *Two remeshes.* A remesh of the remesh, by a split of the parts, has
   the sink conductances, rates, forms, relations, full conductances and
   memories of the remesh of the units by the unions, where both are
   admitted. The level of a union that holds one part is the same by both. Otherwise the level by two
   steps is that of the rest of the parts as units, each at its own level.
5. *The remesh by single units returns the medium.*

*Proof.* (1) The sums are positive and so is `L_A`, since `P_A > 0`. A
unit alone falls from `L + X` to `L` at the rate `g r`, so its period is
`log(1 + X / L) / (g r)`, which is `P_A` for the level, rate and sink
conductance of the part. The pairs between two parts of a complete medium
number `n_A n_B`. Solved for the second: the parts of rates `(1, 0.95)`
and `(0.8, 0.77, 0.74)` with `kappa = 0.1` have the levels 1.041 and 1.062
of that of a unit. (2) Proposition 36 gives the row of the content, in
which the relations inside the part cancel. With one form in every part
each term of the sum holds the content of a part in place of the form of
a unit, and the sum is `g_A (x_A - s) + sum_B k_AB (x_A - x_B)`. (3)
While the units of every part hold one form the relations inside a part
carry nothing, and the outflow of a unit holds its sink term and its
relations with the units of other parts, which are the same for every
unit of its part. The units of a part then fall alike, their margins over
their level are equal and reach zero together, and a rise of the units of
another part lowers them alike: the units of a part emit at one instant
and keep one form and one memory. Two units of two parts read one weight,
of one distance of stages and one pair of held periods, so their
relations still depend only on their parts. That keeps the conditions
from one instant to the next. The outflow of a part is then the sum of
those of its units, and so is its margin over a level equal to theirs.
The sum of the relations of two parts moves as one relation with the sum
of their full conductances. The period that a part has alone is that of
its units, so the gate decides alike. (4) The sums of sums are sums. The content of a union counts every
part by its inverse rate and every unit of it by its own, which is the
content of the union of the units. A part alone in its union keeps its
level in the second remesh. (5) A part of one unit keeps every quantity.

For the third statement the level of a part of equal units is that of its
units when its rest is the state in which they hold one form, which is a
state of rest with the period of a unit alone. The solver takes the rest
that it finds as the only one. Under the same condition the two levels of
the fourth statement agree for parts of equal units.

The row of the second statement is the chain rule that U5 states for a
hierarchy ([grammar](UNIFIED_GRAMMAR_RULES.md)), with the
content as the representation of a part by its units: the derivative of
the content by the form of a unit is the rate of the part over that of
the unit. U5 also asks a Coherence or a Self-organization near a
Recursivity of depth above one. Whether the words of the set supply it
is not examined here.

The proposition leaves two things to the runs. For parts of unequal units
the law on the remesh is the shaped law of the steps before, which gives
the rhythms of the units within one percent in 220 runs of 227 and is not
the law of the units. And nothing above says whether domains group again:
whether a medium of domains organizes itself as a medium of units does.

**The registered network action.** Proposition 15 left open which
sampling of its history a unit can make with the clock of the law: the
echo needs a clock beside the form. The memory of emissions gives one, the
period that the unit holds. With delays of whole numbers of that period
the first statement of Proposition 15 applies to a unit that repeats: the
echo changes nothing. It then acts only on a unit that does not repeat,
toward its past. No result of the set asks for that, and the action is
not executed here.

**The criterion, the cases and the grid, declared before any run.** Two
readings. The first is in the engine, on settled media: four runs of the
[grid of the step before](#floor-rule-self-organization) on the complete
medium of 12 units, each taken at the state at which that grid opened its
stretch, after 1200 events per unit, with its parts, relations and
memory. From that state the research law runs twice over a time of 20,
twenty periods of a unit of rate one: on the units, and on the remesh by
the parts.

| Case | `kappa` | Share | Rates | Parts in the grid |
| --- | --- | --- | --- | --- |
| A | 0.3 | 1 | stepping 0.6 | 5, 4 and 3 units |
| B | 0.1 | 0.01 | stepping 0.3 | 8, 3 and 1 |
| C | 0.1 | 0.1 | drawn within 0.3, seed 72 | 4, 4, 3 and 1 |
| D | 0.1 | 0.1 | drawn within 0.15, seed 72 | 7 and 5 |

All four start with no relation, from the first of the two starts.

The second reading is in the exact models, on media that still form: the
144 runs of the [grid of domains](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-domains),
with `kappa` of 0.1 and 0.3 on the media of 12 and of 24, under the gate
and the write of the two steps before. The units run the 12 windows of 100
events per unit. The parts of the first window that holds a part of
several units are remeshed at its end, and the shaped law runs on them for
the time that the units still run. Its domains *group* when they share
every emission over the time of the last window of the units. A run is in
scope when the remesh is admitted and the last parts of the units are
unions of the first ones.

| Regularity | Criterion |
| --- | --- |
| R1. The law on the domains gives the rhythms of the units | In each case every part emits as one over the run on the units, and the rhythm of every domain in the run on the remesh lies within 0.01 of that of its part in the run on the units. |
| R2. The remesh in the engine is the shaped law | In each case the run on the remesh has the instants of the exact shaped law: the same domains at each, within `1e-6` in time. |
| R3. A second remesh leaves a settled medium | In each case no two domains share every emission of the run on the remesh, and the remesh of the remesh by its single domains returns it within `1e-12`. |
| R4. The domains group as the units do | In a run in scope the unions of the groups of the law on the domains are the last parts of the units. The law repeats in formation when this holds in at least nine runs of ten in scope. |

Recorded with no criterion: the agreement of the run on the units with
the exact model of the units; the relations between the domains at the
end of both runs; for R4, the runs out of scope with their reason, the
runs in which the first parts are already the last, the number of groups
of several domains, and the rhythm of each last part in both laws.

The readings decide the question as follows. R1 and R2 say whether the law
on the medium of domains gives the organization of the units, and R3
whether a second remesh leaves a settled medium as it is. R4 says whether
domains group again while a medium forms, which is a third level.

**Stated before the runs.**

- R2 and the second half of R3 are expected to hold: the first by the
  tests of the engine against the exact models, and the second by the
  fifth statement of Proposition 41.
- R1 is expected to hold in the four cases. The exact shaped law gave the
  rhythms in 220 runs of 227 over 300 events per unit, and the time of the
  cases is shorter. The first half of R3 is expected with it: the parts of
  a settled run hold different rhythms.
- Seen before the declared runs, on media outside them. In the engine,
  seven units of stepping 0.6 with `kappa = 0.3` at a share of one, and
  eight of stepping 0.3 with `kappa = 0.1` at a share of 0.1: the rhythms
  of the domains lie within 0.11 percent of those of their parts, both
  runs agree with their exact models within `2e-8`, no two domains group,
  and the second remesh returns the first within `1e-16`. In the exact
  models, two formations on the medium of 12 with `kappa = 0.2`, one of
  stepping 0.45 at a share of 0.03 and one of rates drawn within 0.2 at a
  share of 0.3: the units end in parts coarser than their first ones, and
  the law on the first parts groups them into the same last parts, with
  rhythms within 0.09 percent.
- R4 is expected to hold in most runs in scope. Whether in nine of ten is
  not known. A domain of the remesh cannot lose a unit, so a run in which
  a first part splits lies outside what a remesh can give, and how many
  there are is not known.

**Outcome of the cases in the engine.** The four cases ran once and none
broke. In each the parts are those of the grid, every part emits as one
over the run on the units, and no unit refuses in either run.

| Regularity | Outcome |
| --- | --- |
| R1. The law on the domains gives the rhythms of the units | **Held** in the four cases. The rhythm of a domain differs from that of its part by at most `2e-7`, 0.02, 0.14 and 0.04 percent in the cases A to D. |
| R2. The remesh in the engine is the shaped law | **Held** in the four cases: 43, 45, 77 and 40 instants with the same domains, within `6e-8` in time. |
| R3. A second remesh leaves a settled medium | **Held** in the four cases. No two domains share every emission, and the remesh by single domains returns the remesh within `1e-16`. |

Recorded. The run on the units has the instants of the exact model of the
units in the four cases, within `9e-8` in time. The levels of the parts
stand 6 to 20 percent above that of a unit. At the end of both runs the
relation of two domains differs from the sum of the relations of their
units by nothing in case A and by 0.0005, 0.010 and 0.0003 of their full
conductance in the others. In case A the three parts hold rhythms of
0.99, 0.72 and 0.51 and no relation, so each domain runs alone and the
agreement is that of rounding.

**Outcome of the formations.** The grid ran once: 144 runs, none broken.
In 2 no part of several units appears in any window. In the other 142 the
first parts appear in the first or in the second window, and the last
parts of the units are unions of them: no first part splits. The remesh
is refused in 3 of those, at a share of 0.01 on the medium of 24, where
the units of a first part hold different memories. That leaves 139 runs
in scope.

| Regularity | Outcome |
| --- | --- |
| R4. The domains group as the units do | **Held.** The unions of the groups are the last parts of the units in 133 runs of 139, where nine in ten are 126. In 83 runs the units group after their first parts, from 10 first parts to 2 last ones in the median, and the law on the domains ends in their last parts in 78. In 56 the first parts are the last, and the law leaves them so in 55. |

Recorded.

- By medium the criterion holds in 68 runs of 70 on 12 units and in 65 of
  69 on 24. By `kappa`, in 66 of 70 and 67 of 69. By share, in 45 of 48, 47
  of 48 and 41 of 43 at 1, 0.1 and 0.01.
- The law on the domains holds 152 groups of several domains, in 83 runs.
  Of them 107 hold a first part of several units, and 55 hold two or more.
- Of the 139 runs the units end in one part in 32 and in several in 107.
- In the 133 runs the 333 last parts differ in rhythm between the two laws
  by 0.015 percent in the median. The difference lies within one percent
  for 326 parts, and for every part in 126 runs. The largest is 3.3
  percent.

Of the statements made before the runs: R1, R2 and R3 held as expected.
R4 was expected in most runs and not known for nine of ten: it holds in
133 of 139. No run lies outside what a remesh can give by a first part
that splits.

**Read after the runs, and no declared regularity.**

- **The six runs that fail differ by one unit.** In each the two laws
  differ by the place of one unit that was single at the remesh. In four
  it ends in the neighbouring part: the law on the domains ends in parts
  of 4 and 20 units where the units end in 3 and 21, in 3 and 21 against
  2 and 22, in 5, 9 and 10 against 5, 8 and 11, and in a pair of the
  units 14 and 15 against one of 13 and 14. In one the units form a pair
  that the law on the domains does not, and in one the reverse.
- **Where the rhythms differ.** In 7 runs a rhythm differs by more than
  one percent. In three the medium of 24 ends in one part, and its
  domains as one group stand 1.9 to 2.3 percent from its rhythm: the
  group rests as its parts do, each at its own level, by the fourth
  statement of Proposition 41.
- **The level of a union by two steps.** Solved on five sets of bands of
  6, 8 and 12 units with `kappa` of 0.1 and 0.3: the period of a union by
  two remeshes differs from its period by one by 0.04 to 0.53 percent.
- **Domains in rhythm and apart in stage.** In the
  [grid of the step before](#floor-rule-self-organization) 4 pairs of
  parts of 3906 keep one emission for one at a fixed distance of stage,
  and the shaped law repeats the four. They share no emission, so they
  are two domains.

**What this decides.**

- **A domain is a unit of the research law of the engine.** With its
  level as its floor, the sums of its units and their memory, the law
  runs on a medium of domains as it runs on units, with the registered
  Emission under live grammar, and it agrees with the exact shaped law.
  For parts of equal units it is the law of the units, by Proposition
  41. For the settled parts of unequal units of four cases it gives
  their rhythms within 0.14 percent. An Emission of a domain is executed
  on the unit that stands for it in the remesh. It is the joint emission
  of its units for parts of equal units, by the third statement, and a
  measured approximation of it otherwise.
- **A settled medium is its own second level.** Its domains hold
  different rhythms, no two group, and a second remesh returns it.
- **While a medium forms, domains group, and the law on them gives it.**
  In 83 runs of 139 the units go on grouping after their first parts.
  The law on those parts as domains ends in the same last parts in 78 of
  them, and it leaves the first parts in 55 of the 56 runs where the
  units do. Of the 152 groups that it forms, 55 hold two or more domains
  of several units: a third level, by the same law. By the declared
  outcomes the law gives the organization and domains group again.
- **A part does not split.** In the 142 runs with a part of several
  units the last parts are unions of the first ones. The organization
  grows by joining.
- **Recursivity has a function that a result asks for.** The remesh
  carries the law to the scale of the domains with the memory of each,
  and it composes: two remeshes are the remesh by the unions in every
  quantity but the level of a union of unequal parts. It is a rule of a
  research law, stated against the registered topological remesh, which
  is not executed, and it selects no event: when a medium is remeshed is
  supplied.
- **Limits.** Complete media, the two starts and the conductances of the
  grid, and four cases in the engine over twenty periods. The window of
  100 events per unit that defines a part is supplied, and so is the time
  of the remesh. The level of a group is not written again when domains
  group: the law keeps the levels of its parts. The grammar that the registered Mutation,
  Self-organization and Recursivity ask for is not examined.

<a id="floor-rule-grammar-words"></a>
## The grammar of the three contracts

The four steps gave Mutation, Self-organization and Recursivity a function
as a rule of a research law. Only Emission executed as a registered stage,
and the context that the grammar asks of those three operators was left
unexamined. This section names the occurrences of the law as operators,
which gives a unit and a domain their words, and reads the registered
grammar on them. It adds no rule to the dynamics: no form, relation or
memory depends on a name.

**The occurrences and the words.**

| Occurrence of the law | Operator | Read from | Executed as |
| --- | --- | --- | --- |
| A unit emits. | Emission (AL) | The set. | The registered stage, under live grammar. |
| A unit takes the period of an emission that comes inside the quarter turn of the end of its own cycle. | Coherence (IL) | The founding document: the reorganization of a node comes to rest after it emits, and in its example a Coherence follows an Emission at one frequency, where a mutation comes when the frequency rises ([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-three-operators-left-outside-in-the-founding-document)). | The registered stage, with the pressure refresh. |
| An emission reaches a unit outside the quarter turn: its own emission before three quarters of its own cycle, or the emission of a related unit while it stands outside the quarter turn of every emitter among its relations. | Dissonance (OZ) | The founding condition of Dissonance, an incoming emission that does not fit in phase. Its second half is the rule of the [cycle](FLOOR_PRESSURE.md#floor-rule-cycle), read on stages. | Asked of the live grammar, then the registered stage with the pressure refresh. |
| A unit returns to its own period from one that it had taken: a break. | Mutation (ZHIR) | The [contract of Mutation](#floor-rule-mutation). | Asked of the live grammar and recorded when admitted. |
| The write of an instant moves a relation of a unit. | Self-organization (THOL) | The [contract of Self-organization](#floor-rule-self-organization). The write changes the outflow of both units of a pair, so each of the two has the occurrence. | Asked of the live grammar and recorded when admitted. |
| A medium is remeshed. | Recursivity (REMESH) | The [contract of Recursivity](#floor-rule-recursivity). | The registered stage on every domain, with a declared depth. It is an advisory. |

For a unit at an instant the order is: its Emission; the Dissonance of that
emission; its Mutation or its Coherence; and, once every event of the
instant has run, the Dissonance of a reception and then its
Self-organization.

Supplied by this naming. The two occurrences named Coherence and
Dissonance are conditions of the law that held already, and the registered
stages execute at them with the pressure refresh: in a set that computes
its pressure a write of stored pressure leaves nothing, which is the
[reduction](FLOOR_PRESSURE.md#floor-rule-pressure-floor) of those two
operators. A relation counts as moved from `1e-9` of its full conductance.
A unit has one Self-organization at an instant, whatever the number of its
relations that moved. The registered stages of Mutation and of
Self-organization are not executed.

**Proposition 42 (what the grammar asks of the words).** The incremental
grammar reads, for a unit, the last six operations that the engine keeps
for it, its debt and whether it ever executed Coherence.

1. *With Emission alone.* A unit whose history holds Emissions alone is
   refused every Mutation, by U4a and by U4b, and every Self-organization,
   by U4b. So the grammar admits no occurrence of the two contracts in the
   law as the four steps left it.
2. *A break has its Coherence.* With the context of the table, a unit that
   breaks executed Coherence at its emission before, and that Coherence
   lies among its last four operations. U4a does not refuse the break, and
   the earlier Coherence that U4b asks is there.
3. *A break is admitted exactly without debt.* Let `d` be the debt of the
   unit before the instant. At `d = 0` the Dissonance of its emission is
   admitted and so is its Mutation. At `d = 1` the Dissonance is admitted
   and U2 refuses the Mutation. At `d = 2` U2 refuses both.
4. *A write is admitted after a dissonance.* A Self-organization is
   admitted exactly when a Dissonance or a Mutation is among the last
   three operations of the unit. With the context that holds for a unit
   that the instant put in dissonance, when the grammar admitted that
   Dissonance, and for a unit that broke. A unit that emits and takes its
   period is refused, unless the operation before its Emission was a
   Dissonance or a Mutation.
5. *The debt.* Over any stretch of its operations a unit executes at most
   two Dissonances and Mutations more than Coherences and
   Self-organizations.
6. *Recursivity.* The incremental grammar admits the registered
   Recursivity on a domain as its first operation, at any declared depth.
   The word rule U5 asks, for a depth above one, a Coherence or a
   Self-organization among the three operations that follow. It holds for
   a domain whose first emission comes inside the quarter turn of the end
   of its own cycle.

*Proof.* The rules are those of the
[grammar](UNIFIED_GRAMMAR_RULES.md): U4a asks a Coherence or a
Self-organization among the last six operations before a Dissonance or a
Mutation; U4b asks a Dissonance, an Expansion or a Mutation among the last
three before a Mutation or a Self-organization, and an earlier Coherence
before a Mutation; U2 refuses a Dissonance or a Mutation that would raise
the debt above two, and a Coherence or a Self-organization lowers it by
one. (1) A history of Emissions holds none of the operations asked, and
only admitted occurrences enter it, so it stays one. (2) A period other
than its own is one that the unit took at its emission before, where it
executed Coherence, which no rule refuses. It has not emitted since. Its
operations since are Dissonances of receptions and Self-organizations,
then its Emission and the Dissonance of that emission. A Self-organization
among them is a handler nearer than the Coherence. Without one, U2 admits
at most two Dissonances after the Coherence, so three operations at most
follow it. (3) By the second statement U4a refuses neither, and U2 admits
a Dissonance or a Mutation exactly at a debt of one or less. At `d = 2`
the operations after the last Coherence or Self-organization are
Dissonances and the present Emission, so a Dissonance stands just before
that Emission and U4b does not refuse the Mutation: U2 does. (4) No other
rule reads a Self-organization. The last three operations of a unit that
takes its period end with its Emission and its Coherence. (5) is U2. (6)
The incremental grammar reads no depth and admits a generator on an empty
history. A domain that emits inside the quarter turn takes its period: its
word begins with Recursivity, Emission and Coherence.

A unit whose memory was supplied at the start of a run has no history.
Its first break has neither a handler nor an earlier Coherence, and the
grammar refuses it.

The proposition answers the question for the law as it stood, and leaves
two counts to the runs: how often a unit that breaks holds a debt, and
what part of the writes falls on a unit that a dissonance has reached.

**The criterion, the cases and the grid, declared before any run.** Six
cases in the engine. Four are the settled cases A to D of the
[step before](#floor-rule-recursivity): the law runs with its words on
the units over a time of 20, the units are remeshed with a Recursivity of
depth two, and the law runs with its words on the domains over the same
time. Two are formations: the starts of the cases A and C, twelve units
with no relation, over a time of 30. In the exact models, the 144 runs of
the [grid of domains](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-domains)
with an independent reading of the three rules, over the 12 windows of 100
events per unit. The parts of the last window are then remeshed, and the
shaped law runs on them for ten events per domain.

| Regularity | Criterion |
| --- | --- |
| G1. The words change nothing, and the engine keeps those of the reading | In each case in the engine the run with words has the instants of the exact model within `1e-6`, and every decision of the live grammar and the word of every unit and domain are those of the independent reading. |
| G2. A break is admitted | Over the grid the grammar admits the Mutation of at least nine breaks in ten. |
| G3. A write is admitted | Over the grid the grammar admits at least nine in ten of the Self-organizations asked. |
| G4. A domain is stabilized near its Recursivity | Over the grid, in at least nine remeshed runs in ten every domain has a Coherence or a Self-organization among its first three operations. In each settled case in the engine the registered word rule U5 admits the word that the Recursivity of every domain opens. |

Recorded with no criterion: the Dissonances asked, admitted and refused,
with the rule; the writes by the way in which they moved the relations of
the unit and by what the unit did at the instant; the same counts over
the last window; the debts at the end of a run; the units that never
executed Coherence.

The readings decide the question as follows. The first statement of
Proposition 42 excludes that the grammar admits the words as the law made
them. G2 and G3 say whether it admits each contract once Coherence and
Dissonance execute as its context. A contract whose criterion fails is
one that the grammar refuses, in part or in whole.

**Stated before the runs.**

- G1 is expected to hold: the tests set the law against the reading.
- G2 is expected to hold. By the third statement a break is refused only
  on a unit in debt, and the Dissonance of a reception is followed by a
  Self-organization when the write moves the relation, which takes the
  debt back.
- G3 is expected to fail. By the fourth statement the write of a unit
  that emits in step is refused, and the relations of units that emit
  together are raised by such writes. What part of the writes is admitted
  is not known.
- G4 is expected to hold: a settled domain emits near its own period.
- Seen before the declared runs, on media outside them. In the engine,
  six units of stepping 0.3 with `kappa = 0.3` at a share of one over a
  time of 10: three breaks, all admitted, and 8 Self-organizations
  admitted of 56. Six units of stepping 0.45 with `kappa = 0.9` at a
  share of 0.3: one break, admitted, 37 Self-organizations admitted of
  115, and 4 Dissonances of 33 refused by U4a. In both, and on five units
  of stepping 0.6, every decision and every word is that of the reading.
  Two settled media of seven and of eight units: the same for units and
  for domains, every domain begins with Recursivity, Emission and
  Coherence, and U5 admits it. In the exact model, thirty runs of six
  units with a break over a time of 10: 48 breaks, all admitted, and in
  each run 4 to 45 Self-organizations admitted against 35 to 103 refused.

**Outcome of the cases in the engine.** The six cases ran once and none
broke.

| Regularity | Outcome |
| --- | --- |
| G1. The words change nothing, and the engine keeps those of the reading | **Held** in the six cases. Every run with words has the instants of the exact model, and the 6655 decisions of the live grammar, with the words of every unit and domain, are those of the reading. |
| G4, in the engine | **Held.** The registered rule U5 admits the word that the Recursivity opens for each of the 12 domains of the four settled cases. Each begins with Recursivity, Emission and Coherence. |

Recorded. The first formation holds 8 breaks. Each follows the Dissonance
of its emission and is admitted. The grammar admits 47 of the 211
Self-organizations asked in that formation and 708 of 1534 in the second,
and it refuses the others by U4b alone. It refuses 30 Dissonances of 1250
over the six cases, all by U4a: a run in the engine starts with empty
histories, and a unit that has not yet taken a period has no handler. In
case A the three parts are unrelated: no relation moves, no emission
reaches a unit out of phase, and the words hold Emissions and Coherences
alone.

**Outcome of the grid.** The grid ran once: 144 runs, none broken. They
hold 35.8 million Coherences, of which the reading refuses none, and
every unit executes one in every run.

| Regularity | Outcome |
| --- | --- |
| G2. A break is admitted | **Held.** The grammar admits 53,636 breaks of 55,113. Of the 87 runs with a break, every break is admitted in 85, and 96 in a hundred or more in the other two. Each of the 1,477 refused is refused by U2 alone, as the third statement says. |
| G3. A write is admitted | **Failed**, as expected. The grammar admits 5,983,159 Self-organizations of 20,447,660: three in ten. No run reaches nine in ten. The share admitted in a run goes from none to 0.60, with a median of 0.22, and every refusal is by U4b alone. |
| G4. A domain is stabilized near its Recursivity | **Held.** Of the 144 runs 32 end in one part and 3 are refused a remesh. In the other 109, each of the 362 domains begins with Recursivity, Emission and Coherence. |

Recorded. The Self-organizations asked, by what the unit did at the
instant:

| What the unit did at the instant | Asked | Admitted |
| --- | --- | --- |
| It did not emit and stood outside the quarter turn of every emitter among its relations. | 4,616,961 | 4,614,090 |
| It emitted before three quarters of its own cycle and held its own period already. | 106,452 | 106,261 |
| It broke. | 55,098 | 55,098 |
| It emitted and took the period. | 10,518,187 | 482,596 |
| It did not emit and stood inside the quarter turn of an emitter among its relations. | 4,941,056 | 722,169 |
| It did not emit and was related to no emitter. | 207,344 | 2,945 |
| It emitted for the first time. | 2,562 | 0 |

- A unit that a dissonance reached, the first three rows, is admitted in
  4,775,449 cases of 4,778,511. A unit in step, the other four, is
  admitted in 1,207,710 of 15,669,149: one in thirteen.
- By the way in which the write moved the relations of the unit: 640,036
  admitted of 6,534,053 that only raise them, 5,214,414 of 11,257,192 that
  only lower them, and 128,709 of 2,656,415 that do both.
- By share: 0.31, 0.31 and 0.09 of the Self-organizations are admitted at
  0.01, 0.1 and 1.
- Dissonances: 7,779,539 asked, of which 161,565 at an emission and the
  others at a reception. The grammar refuses 32,104 by U2 and 3,062 by
  U4a.
- Over the last window a unit that a dissonance reached is admitted in
  every one of 376,837 cases, and a unit in step in 87,748 of 1,243,898.
  Five runs still hold breaks there, 4,836 in all.
- At the end of the runs 191 units of 2,592 hold a debt of one and one a
  debt of two, in 31 runs.
- On the domains, over ten events each: 4,701 Self-organizations admitted
  of 9,821, and 199 Dissonances of 4,353 refused, 186 of them by U4a
  before the first Coherence of the domain.

Of the statements made before the runs: G1, G2 and G4 held and G3 failed,
as expected. No count contradicts Proposition 42: a break is refused by U2
alone, a Self-organization by U4b alone, and a Dissonance by U2 or by U4a.

**Read after the runs, and no declared regularity.**

- **What the grammar refuses of the write.** Three kinds of occurrence
  make up the refusals. The raising of the relations of units in step,
  which builds a domain and holds it: 6,316,227 writes that only raise,
  of which 628,138 are admitted. The creation of a relation with an
  emitter to which the unit was not related: 207,344, of which 2,945. And
  the lowering of its relations by a unit that takes its period:
  4,454,838, of which 206,451. When the other unit of such a pair stands
  apart, the grammar admits the write at that unit and refuses it at this
  one.
- **Why a unit in step is sometimes admitted.** By the fourth statement,
  when a Dissonance or a Mutation is among its last three operations: a
  Dissonance that no write followed, or one of an instant just before.
- **The breaks come from few runs.** Of the 55,113 breaks 53,625 fall at
  a share of 0.01, where a unit that does not settle goes on taking and
  refusing a rhythm. At a share of one the 360 breaks are all admitted.

**What this decides.**

- **The law of the four steps acted outside the grammar.** With Emission
  as its only executed operator it gave no Mutation and no
  Self-organization a context that the grammar admits. That is proved.
- **Coherence and Dissonance are the context, and they change nothing.**
  A unit that takes a period stabilizes, and an emission that reaches a
  unit outside the quarter turn puts it in dissonance: both are
  conditions of the law, read from the founding document. The registered
  stages execute at them in the engine and the dynamics stays as it was.
- **The grammar admits the Mutation of the contract.** A break has its
  earlier Coherence, its handler and the Dissonance of its emission, and
  the grammar refuses it only on a unit in debt: in 3 cases of a hundred.
- **It admits the opening of a domain by Recursivity.** A settled domain
  takes its period at its first emission, and U5 holds for every one of
  the 362 domains of the grid and the 12 of the engine.
- **It does not admit the write as one contract.** It admits the write
  at a unit that a dissonance has reached, nearly always, and refuses it
  at a unit in step, twelve times in thirteen. The contract of
  Self-organization names two things with one operator. The lowering of
  the relations of a unit with those out of phase with it follows a
  dissonance, and the grammar admits it. The raising and the creation of
  relations between units in step follow none. The founding document
  gives those to Coupling, which joins two nodes whose phases agree, and
  the grammar has a rule for it, U3, whose bound is the gate of the
  weight.
- **By the declared outcomes** the grammar admits the words of Mutation
  and of Recursivity once Coherence and Dissonance execute, and it
  refuses a part of those of Self-organization. Whether the contract or
  the rule yields is for the owner to decide, and the split of the write
  was the next question ([gate](#floor-rule-grammar-gate)).
- **What each rule says of the set.** U4b: a unit reorganizes its
  relations only after an emission out of phase has reached it. U4a: only
  a unit that stabilized among its last six operations can be put in
  dissonance. U2: a unit holds at most two dissonances above its
  stabilizations, which refused 32,104 Dissonances and 1,477 breaks.
- **Limits.** The grammar is read on the law and gates nothing: a refused
  occurrence still acts. The registered stages of Mutation and of
  Self-organization are not executed, and those of Coherence and of
  Dissonance leave no write. One Self-organization is counted for a unit
  and an instant, and a relation counts as moved from `1e-9` of its full
  conductance, so the long runs at a slow share weigh most in the counts.
  Complete media, the two starts and the conductances of the grid.

<a id="floor-rule-grammar-gate"></a>
## The grammar as a gate of the write

In the reading above the grammar gated nothing: an occurrence that it
refused still acted. The owner decided on 2026-12-05 that the work goes on
with the grammar as a gate. This section states the law in which a
refused occurrence does not act, derives what that gate leaves and sets
its organization against that of the law without it.

**The contract.** The write of a relation is split by its direction, and
the rest of the law is that of the four steps with the
[words](#floor-rule-grammar-words) of its occurrences.

- *A relation whose goal lies above it rises*, by the share, as before.
  Its goal is positive, so its two units stand inside the quarter turn:
  the wrapped comparison of U3 holds for the pair. This is the function
  that the founding document gives Coupling, and no rule gates it here.
- *A relation whose goal lies below it falls only through a
  Self-organization.* Each of its two units asks the grammar for one,
  once for a unit and an event, and the relation falls by the share when
  one of them is admitted. Otherwise it stays as it is. A fall of less
  than `1e-9` of the full conductance is no move and is not written.
- *A break that the grammar refuses is not a break.* The unit does not
  return to its own period: it takes the time since its last emission as
  its period, as a unit with a memory alone does.
- *The Dissonance of a reception is asked at each event*, by a unit that
  has not emitted at the instant, is related to an emitter of the event,
  stands outside the quarter turn of every such emitter and has not asked
  at the instant. The order of an event is then: its Emissions, the
  Dissonances of emissions and of receptions, the Coherence or the
  Mutation of each emitter, and the write.

What it changes in the registered stages. The registered Coupling creates
a relation only toward an isolated unit or between two components, writes
none that exists and pushes phases, and its admission asks one neighbour
inside the quarter turn. Here the raising of a relation is the rule of
resonant relations as it stood, whose weight carries the bound of U3 for
the pair. The registered Coupling is not executed and no Coupling is
recorded in a history. The registered stages of Mutation and of
Self-organization are not executed either: the grammar decides on their
codes, and the law acts.

**Proposition 43 (what the gate leaves).** Take the law of the four steps
under that gate.

1. *The gate only keeps.* An event of the gated law differs from the same
   event of the law without the gate by the relations that the gate keeps
   from falling and by the period of a unit that is refused a break, and
   by nothing else. A state in which no relation would move and no unit
   would break is one state of both laws: the states of rest of
   Propositions 38 and 39 are states of rest under the gate.
2. *Between two dissonances a relation does not fall.* While neither of
   its units is admitted a Self-organization, the relation of a pair does
   not fall. At a share of one it then holds the largest goal that it has
   read, or what it held before.
3. *What lets a relation fall.* A relation falls at an event only when
   one of its two units holds a Dissonance or a Mutation among its last
   three operations. A unit that a reception puts in dissonance holds a
   relation with an emitter outside the quarter turn, whose goal is zero.
   When that relation exceeds `1e-9 kappa / epsilon` the unit lowers it
   at the same event, and its debt returns to what it was.
4. *A unit that has never taken a period cannot let go.* A unit with no
   Coherence and no Self-organization among its last six operations is
   refused every Dissonance, by U4a, and so every Self-organization. Its
   first stabilizer can only be a Coherence, which it executes at an
   emission inside the quarter turn of the end of its own cycle. If units
   in step among themselves open it earlier than that, the relations that
   open it do not fall: the units in step are refused as well. Its
   capture lasts as long as they open it.

*Proof.* (1) By the contract the emissions, the raises, the context and
the memory of a unit that takes or keeps its period are those of the law
without the gate. Where nothing moves there is nothing to keep. (2) A
relation falls only by the second clause of the contract. A raise takes
it from `k` to `(1 - epsilon) k + epsilon G`, above `k`, and to `G` at a
share of one. (3) is U4b, the only rule that reads a Self-organization.
The Dissonance of a reception asks a positive relation with an emitter
of the event outside the quarter turn, where the weight is zero, so the
write takes that relation to `(1 - epsilon) k`. The Dissonance raised
the debt by one and the Self-organization lowers it by one. (4) U4a asks
a Coherence or a Self-organization among the last six operations before
a Dissonance, and U4b a Dissonance or a Mutation among the last three
before a Self-organization, so a unit with neither can only begin with a
Coherence. A unit that emits and takes its period ends its operations
with an Emission and a Coherence, and is refused unless a Dissonance or
a Mutation stands just before them.

The second statement makes the relation of two units in step a memory of
the best resonance that they have had, where without the gate it is a
mean of the weights that it read
([Proposition 34](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-share)).
The fourth names a state that the law without the gate does not have: a
unit held by units whose rhythm it refuses.

**The criterion, the cases and the grid, declared before any run.** In
the exact models, the 144 runs of the
[grid of domains](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-domains),
over the 12 windows of 100 events per unit, under the gate. The parts of
the last window of the law without the gate are those of the
[grid of the words](#floor-rule-grammar-words), which ran that law on the
same runs. In the engine, two formations under the gate: the starts of
the cases A and C, twelve units with no relation, over a time of 30.

| Regularity | Criterion |
| --- | --- |
| H0. The engine runs the gated law | In each formation the research law has the instants of the gated exact model within `1e-6`, its relations within `1e-6`, and the same decisions, words and counts of relations raised, lowered and kept. |
| H1. The organization forms | In every run in which the law without the gate ends with a part of several units, the gated law ends with one. |
| H2. It settles | No unit refuses over the last window, in at least nine runs of ten. |
| H3. A part holds close rates | Over the last window the slowest rate of every part of several units is at least three quarters of the rhythm of that part, in at least nine in ten of the runs with such a part. |
| H4. Parts of disparate rhythm are unrelated | Two parts whose rhythms over the last window differ by more than 0.3 of the faster keep at most 0.01 of their full conductance at the end, in at least nine in ten of the runs with such parts. |
| H5. The same organization | The parts of the last window are those of the law without the gate, in at least nine runs of ten. |

Recorded with no criterion: the relations raised, lowered and kept; the
breaks that the grammar refuses; the decisions of the grammar; the units
in parts of several units and the number of parts under both laws; the
runs in which the parts of one law are unions of those of the other; each
count by medium, by `kappa` and by share.

The readings decide the question as follows. With H1 to H5 the gated law
gives the organization of the law without the gate, and the dynamics
carries the grammar. With H1 to H4 and without H5 it gives another
organization that settles. Without H1 or H2 it does not form or does not
settle.

**Stated before the runs.**

- H0 is expected to hold: the tests set the law against the gated model.
- H1 is expected to hold, and H3 and H4 in the runs that settle. A raise
  is not gated, and a unit that an emission reaches out of phase lowers
  its relations as before.
- H2 is expected in most runs and not known for nine in ten. By the
  fourth statement a unit that is opened early before it has ever taken a
  period stays captured, and H2 and H3 fail in a run that holds one. How
  many runs do is not known.
- H5 is not expected to hold in nine runs of ten. By the second
  statement the relations of units in step stay above those of the law
  without the gate, so a unit near the edge of a part can end elsewhere.
- Seen before the declared runs, on media outside them. In the exact
  models, six runs of eight to ten units over 360 events per unit: the
  gated law forms parts and no unit refuses after the first sixth of the
  run in any of them; its parts are those of the law without the gate in
  three, and in the others parts of 3, 3, 1 and 1 units against 3, 2, 2
  and 1, of 3, 2 and three single units against 3 and five, and of 6 and
  4 against 7 and 3; the gate keeps 13 to 46 in a hundred of the
  relations that would fall, and refuses no break. One run of twelve
  units of stepping 0.45 with `kappa = 0.2` at a share of 0.3 through the
  windows of the grid: parts of 6, 5 and 1 under both laws. In the
  engine, four formations of six and of eight units over a time of 10 to
  14: the instants, decisions, words and counts of the gated model, and
  its relations within `3e-8`.

**Outcome of the cases in the engine.** The two formations ran once and
neither broke.

| Regularity | Outcome |
| --- | --- |
| H0. The engine runs the gated law | **Held** in both. The research law has the 90 and the 192 instants of the gated exact model, its 2340 decisions and its words, and its relations within `4e-7`. The counts agree: 158 relations raised, 55 lowered and 61 kept in the first formation, and 968, 864 and 161 in the second. |

Recorded. The first formation holds 5 breaks, all admitted. The gate keeps
from falling 61 relations of 116 in the first formation and 161 of 1025 in
the second.

**Outcome of the grid.** The grid ran once: 144 runs, none broken.

| Regularity | Outcome |
| --- | --- |
| H1. The organization forms | **Held.** The gated law ends with a part of several units in each of the 142 runs in which the law without the gate does. |
| H2. It settles | **Held, by one run.** No unit refuses over the last window in 131 runs of 144, where nine in ten are 130. Without the gate 139 runs settle. |
| H3. A part holds close rates | **Held**: 132 runs of 142, where nine in ten are 128. The ten that fail are among the 13 that do not settle. |
| H4. Parts of disparate rhythm are unrelated | **Held**: 55 runs of 58, where nine in ten are 53. The three that fail do not settle. |
| H5. The same organization | **Failed**, as expected: the parts are those of the law without the gate in 97 runs of 144. |

Recorded.

- The parts are the same in 55 runs of 72 on 12 units and in 42 of 72 on
  24; in 42 of 72 at `kappa = 0.1` and in 55 at 0.3; in 31, 34 and 32 of 48
  at the shares of 0.01, 0.1 and 1. Among the 130 runs that settle under
  both laws they are the same in 94.
- In the 47 runs that differ, the fewest units to move from one split to
  the other are 1 in 21 runs, 2 in 12 and 3 to 10 in 14, with a median of
  2: in all, 123 units of the 2,592 of the grid. The gated parts are
  unions of the others in 15 runs, the reverse holds in 5, and neither
  in 27.
- The gated law ends in one part in 35 runs, against 32, and holds 2,467
  units in parts of several units, against 2,478.
- The gate keeps from falling 11.4 million relations of the 32.5 million
  that would fall: 35 in a hundred, and 39 in the median run.
- Breaks: 199,744, against 55,113 without the gate. Of them 199,002 fall
  in the 13 runs that do not settle. The grammar refuses 2, at which the
  unit takes the period.
- The grammar refuses 493,596 Dissonances of 8.2 million: 369,299 by U4a,
  of which 366,293 in the runs that do not settle, and the others by U2.
  It admits 4,664,052 Self-organizations and refuses 8,934,004.

Of the statements made before the runs: H0, H1, H3 and H4 held as
expected, and H3 and H4 fail only where a run does not settle. H2 was
expected in most runs and not known for nine in ten: it holds by one run.
H5 was not expected to hold, and it does not.

**Read after the runs, and no declared regularity.**

- **Captured units.** Four runs, all at a share of one, hold the state of
  the fourth statement of Proposition 43: units that never took a period
  and go on being opened early, with 16,691 to 258,979 Dissonances
  refused by U4a. In one of them, 24 units of rates drawn within 0.3 at
  `kappa = 0.3`, the whole medium emits as one from the first window on:
  nine units refuse at every emission, the slowest stands at 0.57 of the
  common rhythm, and the gate keeps 1.9 million relations from falling.
  Without the gate that run ends in parts of 15 and 9.
- **Units that go on taking and breaking.** Of the nine other runs that
  do not settle, eight are at the shares of 0.1 and 0.01, and four do not
  settle without the gate either. Their units at the edge of a part take
  its period and break from it in turn, up to 48,321 times in a run, and
  the grammar admits those breaks.
- **Where a run settles the gate changes little.** The 131 runs that
  settle hold 742 breaks in all, every part of several units holds rates
  within a quarter of its rhythm, and no two parts of disparate rhythm
  stay related.
- **The capture follows from where Coherence is read.** A unit has a
  handler only once it has taken a period. If it executed Coherence at
  each of its emissions, as in the
  [cycle](FLOOR_PRESSURE.md#floor-rule-cycle) of the founding document,
  it would have one from its first emission and the fourth statement
  would not hold. That reading was not run.

**What this decides.**

- **The grammar can gate the law, in the engine.** The research law runs
  with a refused occurrence that does not act, and it is the gated exact
  model in every instant, decision and relation of two formations.
- **Under the gate the organization forms and settles in nine runs of
  ten, and it is another one in a third of them.** By the declared
  outcomes the gated law gives another organization that settles: the
  dynamics does not carry the grammar as it stands. The two organizations
  are close: where they differ, two units change part in the median.
- **The gate adds a state that the law does not have.** A unit that has
  never stabilized cannot let go, and units in step cannot let it go
  either. It is proved, and four runs hold it. In such a run the
  threshold of resonance of Proposition 39 does not bound a part: a set
  wider than a quarter emits as one.
- **A relation becomes a memory of the best resonance.** Between two
  dissonances it does not fall, and the gate keeps a third of the falls
  of the law without it.
- **What is left to the owner and to the program.** The gate is a rule of
  a research law, with three supplied choices that the outcome depends
  on: Coherence is read where a unit takes a period, one admitted unit is
  enough for a relation to fall, and a refused break takes the period.
  The first decides the capture, and it was the next question
  ([Coherence](#floor-rule-coherence-rest)).
- **Limits.** Complete media, the two starts and the conductances of the
  grid, and two formations in the engine. H2 holds by one run. The parts
  of the law without the gate are read from the grid of the words. The
  registered stages of Coupling, Mutation and Self-organization are not
  executed.

<a id="floor-rule-coherence-rest"></a>
## Where Coherence is read

The gate adds one state to the law, the capture of a unit that has never
taken a period, and that state follows from a supplied choice: Coherence
was read where a unit takes a period. The founding document also gives a
node a cycle in which its reorganization comes to rest after it emits, and
the [cycle](FLOOR_PRESSURE.md#floor-rule-cycle) executed Coherence so.
This section takes that second reading under the gate.

**The contract.** A unit executes Coherence right after each of its
Emissions. A unit that takes a period executes nothing more. The order of
an emitter at an event is its Emission, its Coherence, the Dissonance of
that emission when it comes before three quarters of its own cycle, and
its Mutation when it breaks. The rest is the
[gated law](#floor-rule-grammar-gate). The registered Coherence executes
with the pressure refresh, so its write of pressure leaves nothing: the
cycle carried that write into form, and this contract does not.

**Proposition 44 (Coherence after each emission).** Take the gated law
with that reading.

1. *A unit that has emitted holds a handler.* Between two of its
   stabilizers a unit records at most two destabilizers and one Emission.
   A Coherence or a Self-organization therefore stands among its last
   four operations, and U4a refuses it no Dissonance and no Mutation.
2. *An emission out of phase is always put to work.* A unit that emits
   before three quarters of its own cycle is admitted the Dissonance of
   that emission and then a Self-organization. Each of its relations
   whose goal lies below it falls at that event.
3. *No unit stays captured.* Let a unit hold its own period and be opened
   before three quarters of it by units that hold a shorter one. The goal
   of its relations with them is zero, and they fall by the share at that
   event and at each one like it: to nothing at a share of one. It is
   opened by them only for as long as those relations last.
4. *A break is admitted at a debt of one or less*, and U2 refuses it at a
   debt of two.
5. *The rest of Proposition 43 stands.* The gate only keeps, a relation
   does not fall between two dissonances, and a unit in step is refused a
   Self-organization as before.

*Proof.* (1) U2 admits at most two destabilizers above the stabilizers
of a unit, and its Emission is followed at once by its Coherence. So
after a stabilizer the unit records at most two destabilizers, then an
Emission and the next Coherence. (2) The debt is two at most. The
Coherence of the emission takes it to one or less, so U2 admits the
Dissonance, and by the first statement U4a does. That Dissonance is then
the last operation of the unit, and U4b admits its Self-organization.
(3) The periods of the unit and of those that open it differ by more
than a quarter, so the weight of the two periods is zero and so is the
goal. By the second statement the relation falls. (4) The Coherence
lowers the debt by one, and the Dissonance and the Mutation raise it by
one each. (5) Coherence moves nothing, and the clauses of the contract
of the gate are those of the step before.

The first emission of a unit has no period to be early against, so the
law asks no Dissonance at it. A unit that others open at its first
emission is put to work at its second.

**The criterion, the cases and the grid, declared before any run.** In
the exact models, the 144 runs of the
[grid of the gate](#floor-rule-grammar-gate), under the gate with that
reading, with the parts of the law without the gate read from the
[grid of the words](#floor-rule-grammar-words). In the engine, the two
formations of the step before, under the gate with that reading.

| Regularity | Criterion |
| --- | --- |
| K0. The engine runs it | In each formation the research law has the instants of the gated exact model within `1e-6`, its relations within `1e-6`, and the same decisions, words and counts of relations raised, lowered and kept. |
| K1. No unit is captured | In every run, no Dissonance is refused by U4a over the last window. |
| K2. The gated law settles | No unit refuses over the last window, in at least nine runs of ten. |
| K3. A part holds close rates | H3 of the step before. |
| K4. Parts of disparate rhythm are unrelated | H4 of the step before. |
| K5. The same organization | The parts of the last window are those of the law without the gate, in at least nine runs of ten. |

Recorded with no criterion: each count against the gate of the step
before, which settles in 131 runs and has the parts of the law without
the gate in 97; the 13 runs that did not settle under it, and the four
of them that held captured units; the relations raised, lowered and
kept; the breaks, and those that the grammar refuses; the decisions of
the grammar.

The readings decide the question as follows. With K1 and K2 no unit is
captured and the gated law settles. With K1 and without K2 it fails
otherwise, and the runs that fail are read. Without K1 units are still
captured.

**Stated before the runs.**

- K0 is expected to hold, and K1 by the first statement of Proposition
  44: every unit emits long before the last window.
- K2 is expected to hold, in more runs than under the gate of the step
  before: by the third statement the four runs that held captured units
  lose them. The nine runs in which units take a period and break from it
  in turn are not known.
- K3 and K4 are expected where a run settles.
- K5 is not known. The Coherence of each emission lowers the debt of a
  unit, so more of its Dissonances are admitted and fewer relations are
  kept from falling, which brings the law nearer to the one without the
  gate.
- Seen before the declared runs, on media outside them. In the exact
  models, eight runs of 8 to 12 units over 360 events per unit: no
  Dissonance is refused by U4a, no unit refuses after the first sixth of
  a run, and the parts are those of the law without the gate in six,
  against five under the gate of the step before. The pair of rates 1
  and 0.6 that starts as one at a relation of 0.9: the slow unit lowers
  that relation to nothing at its second emission, where the gate of the
  step before holds it for as long as it runs. In the engine, three
  formations of six and of eight units: the instants, decisions, words
  and counts of the model, and its relations within `3e-8`.

**Outcome of the cases in the engine.** The two formations ran once and
neither broke.

| Regularity | Outcome |
| --- | --- |
| K0. The engine runs it | **Held** in both. The research law has the 84 and the 193 instants of the gated exact model with that reading, its 2325 decisions and its words, and its relations within `2e-8`. The counts agree: 135 relations raised, 44 lowered and 36 kept in the first formation, and 967, 869 and 160 in the second. |

Recorded. The grammar refuses no Dissonance in either formation, where
under the gate of the step before it refused 13, and it admits the 6
breaks of the first.

**Outcome of the grid.** The grid ran once: 144 runs, none broken.

| Regularity | Outcome |
| --- | --- |
| K1. No unit is captured | **Held.** U4a refuses no Dissonance in any run, over the last window or before it. |
| K2. The gated law settles | **Held.** No unit refuses over the last window in 136 runs of 144, where nine in ten are 130. Under the gate of the step before 131 runs settle, and without the gate 139. |
| K3. A part holds close rates | **Held**: 137 runs of 142, where nine in ten are 128. The five that fail do not settle. |
| K4. Parts of disparate rhythm are unrelated | **Held**: 57 runs of 59, where nine in ten are 54. The two that fail do not settle. |
| K5. The same organization | **Failed.** The parts are those of the law without the gate in 103 runs of 144, against 97 under the gate of the step before. |

Recorded.

- The four runs that held captured units settle, and three of them end
  in the parts of the law without the gate. The medium of 24 units that
  emitted as one ends in parts of 15 and 9, as it does without the gate.
- Of the 13 runs that did not settle under the gate of the step before,
  6 settle. Eight runs do not settle: seven of those 13 and one more.
  All are at the shares of 0.01 and 0.1, and four of them do not settle
  without the gate either. Of the 139 runs that settle without the gate,
  135 settle.
- The parts are the same as without the gate in 56 runs of 72 on 12 units
  and in 47 on 24; in 43 of 72 at `kappa = 0.1` and in 60 at 0.3; in 31,
  35 and 37 of 48 at the shares of 0.01, 0.1 and 1. Among the 135 runs
  that settle under both laws they are the same in 99. They are those of
  the gate of the step before in 116 runs.
- In the 41 runs that differ, the fewest units to move are 1 in 17 runs,
  2 in 11 and 3 to 10 in 13, with a median of 2: in all, 95 units of the
  2,592 of the grid. The gated parts are unions of the others in 14 runs,
  the reverse holds in 5, and neither in 22.
- The gate keeps from falling 8.9 million relations of 29.2 million: 31
  in a hundred, against 35 under the gate of the step before.
- Breaks: 158,602, all admitted, of which 157,456 fall in the eight runs
  that do not settle. The grammar refuses 72,403 Dissonances of 7.5
  million, all by U2.

Of the statements made before the runs: K0, K1, K3 and K4 held as
expected. K2 was expected in more runs than under the gate of the step
before, and it holds in 136 against 131: the four runs with captured
units settle, as the third statement of Proposition 44 says, and of the
nine others two settle. K5 was not known, and it fails.

**Read after the runs, and no declared regularity.**

- **What still does not settle is not the gate.** In the eight runs that
  do not settle, units at the edge of a part take its period and break
  from it in turn, 3,424 to 49,705 times in a run, at a slow share. Five
  such runs exist without the gate. The grammar admits every one of
  those breaks: each is repaid by the Coherence of the next emission and
  by a Self-organization.
- **The founding document names that loop.** It asks to avoid loops of
  Mutation, and lists among its errors a mutation that is repeated with
  no effective reorganization
  ([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-three-operators-left-outside-in-the-founding-document)).
  The registered grammar has no rule against it: each break is repaid,
  and a Mutation is a destabilizer for the next one.
- **The two gates differ little where both settle.** Their parts are the
  same in 116 runs, and the second keeps fewer relations from falling.

**What this decides.**

- **The capture came from where Coherence was read.** With Coherence
  after each emission a unit holds a handler from its first emission, it
  is proved that none stays captured, and no run holds one.
- **With that reading the gated law settles.** By the declared outcomes
  no unit is captured and the gated law settles: in 136 runs of 144, and
  in 135 of the 139 that settle without the gate.
- **The gated law is still another law.** Its parts are those of the
  law without the gate in 103 runs of 144, and where they differ two
  units change part in the median. Nothing in the set says which of the
  two organizations is the one to keep: no requirement and no
  measurement separates them.
- **The reading of Coherence is settled for the gate, and stays a
  choice.** Both readings come from the founding document. The first
  makes Coherence the mark of a taken period and leaves a unit without a
  handler until it takes one. The second makes it the rest that follows
  each emission, which is how the cycle executed it, and the gate needs
  it.
- **What is left.** Which of the two organizations is kept, with the
  gate or without it. The loop of breaks at a slow share. And the
  medium: every step up to here ran where each unit can relate to every
  other, and the [next section](#floor-rule-medium) leaves that.
- **Limits.** Complete media, the two starts and the conductances of the
  grid, and two formations in the engine. The parts of the law without
  the gate are read from the grid of the words. The loop of breaks at a
  slow share is named and not removed. The registered Coherence executes
  with a write that the refresh takes back.

<a id="floor-rule-medium"></a>
## The law on a medium that is not complete

A medium holds the pairs of units that can relate. Every step above ran
on a complete one. This section takes the law of those steps, with its
memory, the gate of Mutation, the write of Self-organization, the remesh
and the gate of the grammar, to media in which a unit can relate only to
its neighbors. It first states what each proposition used of a complete
medium. The [tests](../tests/operators/test_floor_sparse_media.py) use a
[module](../tests/operators/_floor_sparse_media.py) that owns the cases
and the grid.

**Proposition 45 (what the law reads of the medium).** Take the law of
the steps above on a medium whose pairs have the full conductance
`kappa`.

1. *What is local.* The stage of a unit, the gate of Mutation, the weight
   of a pair, the words of an instant and their admission by the grammar
   read one unit, the two units of one pair or the relations of one unit.
   The first, second and fifth statements of Proposition 38 and
   Propositions 39, 40, 42, 43 and 44 hold on any medium, with every pair
   read as a pair of the medium. So do the first, second, fourth and
   fifth statements of Proposition 41, in which two parts hold `kappa`
   times the pairs of the medium between them.
2. *The wave.* A unit that another opens stood above its level by no more
   than `X` times the sum of its relations with the units that rose
   before it at that instant, which is at most `kappa X` times the number
   of its pairs of the medium with them. In a set that emits as one at
   an instant at which no other unit emits, every unit is therefore
   joined, by pairs of the medium inside the set, to a unit that reached
   its level by itself. On a complete medium of
   `n` units the bound is `kappa (n - 1) X` and grows with the set. On a
   medium in which a unit holds `d` pairs it is `kappa d X`, whatever the
   size of the set.
3. *The outside of a part.* A unit outside a set that emits as one comes
   to hold one relation with each unit of the set that it has a pair
   with, and it holds none with the others.
4. *The row of a part.* The sum of the outflows of the units of a part
   `A` is the outflow of `A` as a unit of the remesh plus

   `D_A = sum_{i in A} c_i (x_i - x_A) - sum_{B != A} sum_{u in B} c_u^A (x_u - x_B)`,

   where `c_i` is the sink conductance of `i` plus its relations with the
   units outside `A`, and `c_u^A` the sum of the relations of `u` with
   the units of `A`. `D_A` is zero when every part holds one form. For a
   part that holds no relation with the outside it is
   `sum (x_i - x_A)`, on any medium.
5. *Parts of equal units.* Call a split *equitable outward* when every
   unit of a part has as many pairs of the medium with each other part
   as every other unit of its part. Let the units of every part have one
   sink conductance, rate, level, form and memory, let the split be
   equitable outward, and let the relation of two units of different
   parts that have a pair depend only on their parts. Then the law keeps
   it so and every part emits as one. With the level of every part equal
   to that of its units, the run of the law on the remesh is the remesh
   of its run on the units. On a complete medium every split is equitable
   outward. A split of a ring into arcs of three units or more is not.
6. *The level of a part.* The state in which a part rests alone holds
   every relation of the medium inside it full. Its period, and the level
   of the part as a unit, read where the rates of the part sit on the
   medium, and not its rates alone.

*Proof.* (1) Each of those statements reads the memory of one unit, the
two units of one pair or the relations of one unit, and its proof takes
no other pair. The sums of Proposition 41 run over the pairs of the
medium. (2) A rise of a unit lowers the outflow of every unit
related to it by `X` times their relation, and a relation is a mean of
goals that do not exceed `kappa`. A unit that is opened stood above its
level by no more than those falls, so it has a pair with a unit that
rose before it. By induction on the waves of the instant it is joined
to a unit that no other opened. (3) The third statement of Proposition 38
is proved pair by pair. (4) Write `x_i = x_A + (x_i - x_A)` and
`x_u = x_B + (x_u - x_B)` in the sink terms and in the relations between
two parts. The relations inside a part cancel, as in
[Proposition 36](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-domains),
and with no relation outside `c_i` is the sink conductance, which is one.
(5) The proof of the third statement of Proposition 41 asks that the
relations of a unit with the units of each other part add to one value
across its part. Here every pair between two parts holds one relation
and every unit of a part holds as many of them. The units at the ends of
an arc have a pair outside it, and those between them have none. (6) The
fixed point of a set at rest reads the matrix of the relations inside
it.

On a complete medium whose readings have come to rest, `c_i` is one
value across a part and `c_u^A` one across another, by the third
statement of Proposition 38: the two sums of `D_A` are then products of
the differences of the forms and of the rates inside a part. On a medium
that is not complete they are not. A unit with no pair outside its part
has `c_i = 1`, and `D_A` holds, to first order, the differences of the
forms inside the parts times the relations of the units at their
boundaries.

**Solved without a run.** The largest stepping of rates, in the order of
the units, at which every unit rests in one domain with the gate of
Mutation:

| Medium | `kappa` of 0.03, 0.05, 0.1 and 0.3 |
| --- | --- |
| Path, 12 and 24 units | 0.03, 0.05, 0.10 and 0.24, at both sizes |
| Ring, 12 and 24 | 0.03, 0.06, 0.11 and 0.25; 0.03, 0.05, 0.10 and 0.25 |
| Regular of degree three, 20 and 40 | 0.06, 0.10, 0.19 and 0.26; 0.06, 0.09, 0.18 and 0.26 |

A complete medium of 12 or of 24 units holds the quarter of the gate at
each of those `kappa` ([table](#floor-rule-mutation)). On a path a set
holds a stepping near `kappa` at any length: the slowest unit is opened
by one rise. On the ring of these rates the slowest unit sits beside the
fastest and two rises open it. The regular media hold about twice
`kappa`. Without the gate the last column reads 0.24, 0.27, 0.26, 0.45
and 0.41 for the path, the two rings and the two regular media, against
0.80 and 0.90 on the complete ones.

**What the proposition gives, before any run.**

- **The grammar reads no medium.** The words of the law, their admission,
  the gate and the reading of Coherence are statements on a unit and its
  relations.
- **A domain is joined by its own relations.** It is a band of rates only
  along the medium: two units of one rate that no chain of close rates
  joins belong to two domains.
- **A medium of few pairs holds less in one domain, whatever its size.**
  What a domain holds is set by the pairs of a unit and not by the units
  of the domain. Below a `kappa` of a quarter over those pairs the wave
  binds before the gate of Mutation does.
- **Where a domain is a unit.** It is one of the same law when it holds
  no relation with the outside, and a part of equal units is one when
  the split is equitable outward. Elsewhere the law on the remesh departs
  from the law on the units by the terms of the boundary.

**The criterion, the grid and the cases, declared before any run.** In
the exact models, the
[grid of domains](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-domains)
carried to four media that are not complete: the rings of 12 and of 24
units, and the regular media of degree three on 20 and on 40 units of
the [sweep of the rule](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-criterion).
Full conductances of 0.1 and 0.3, shares of 1, 0.1 and 0.01, the six
sets of rates in the order of the units and the two starts: 288 runs,
each read twice.

- *Without the gate of the grammar*, by the protocol of the
  [grid of the write](#floor-rule-self-organization): 1200 events per
  unit in twelve windows, a recorded stretch of 300, and the shaped law
  on the parts from the opening of the stretch. The level of a part is
  that of its rest alone with full relations on its pairs of the medium.
  The full conductance of two parts is `kappa` times the pairs of the
  medium between them, and their relation is read over it.
- *Under the gate with Coherence after each emission*, by the protocol
  of the [grid of that reading](#floor-rule-coherence-rest): twelve
  windows, with the parts of the law without the gate taken from the
  first reading.

In the engine, on the ring of 12 units and on a regular medium of degree
three on 12 units, the two formations of the steps before, over thirty
periods, each without the gate and under it with Coherence after each
emission: eight runs. And the cases A and C of the
[remesh](#floor-rule-recursivity) on the ring of 12, each from the state
at which the first reading opens its stretch.

| Regularity | Criterion |
| --- | --- |
| N0. The engine runs the law | In each formation the research law has the instants of the exact model within `1e-6`, its relations within `1e-6` and the same decisions and words, and under the gate the same counts of relations raised, lowered and kept. In each case of the remesh R1, R2 and R3 hold. |
| N1. The runs settle | No unit refuses over the stretch, in at least nine runs of ten. |
| N2. A part holds close rates | The slowest rate of every part of several units is at least three quarters of the rhythm of that part, in at least nine of ten runs with such a part. |
| N3. Parts of disparate rhythm are unrelated | Two parts with a pair of the medium between them whose rhythms differ by more than 0.3 of the faster keep at most 0.01 of their full conductance, in at least nine of ten runs with such parts. |
| N4. A part is joined by the medium | In every run, the pairs of the medium inside every part of the last window join its units. |
| N5. A domain is a unit with a level of its own | The shaped law gives the rhythm of every part within 0.01, in at least nine of ten runs in scope. |
| N6. The rule joins neither everything nor nothing | M4, for every medium and `kappa`. |
| N7. No unit is captured | Under the gate, no Dissonance is refused by U4a over the last window, in every run. |
| N8. The gated law settles | Under the gate, no unit refuses over the last window, in at least nine runs of ten. |
| N9. The same organization under the gate | The parts of the last window under the gate are those without it, in at least nine runs of ten. |

Recorded with no criterion: the sizes of the parts against those of the
complete media; the slowest unit of each part over its rhythm, by medium
and `kappa`, against the stepping solved above; the ratios that the
shaped law gives; how far the units of a part differ in their relations
with a unit outside that has a pair with several of them; under the
gate, the close rates, the disparate parts, the breaks and the relations
raised, lowered and kept.

The readings decide the question as follows. With N1, N2, N3 and N5 the
organization holds on these media as on the complete ones, and with N7
and N8 the gate leaves it so. With the first four and without N7 or N8
it holds without the gate and fails with it. Without one of the first
four it fails on these media, and that one is named. N4 tests the second
statement of Proposition 45, and N6 and N9 are set against the complete
media, where N9 failed.

**Stated before the runs.**

- N0 is expected to hold in the formations: the research law takes the
  pairs of a medium and no step of it reads a complete one. In the cases
  of the remesh R2 and R3 are expected, and R1 is not known: by the
  fourth statement of Proposition 45 the terms of the boundary stand at
  first order.
- N4 and N7 are expected in every run, by the second statement of
  Proposition 45 and by Proposition 44, which reads no medium.
- N1, N2 and N3 are expected. At `kappa = 0.1` the slowest unit of a
  part is expected nearer its rhythm than the gate asks: the wave binds
  first.
- N5 is not known, for the reason given for R1.
- N6 is expected to hold. N8 is expected, and N9 is not known.
- Seen before the declared runs, on media outside them: rings of 8 and
  of 10 units and regular media of degree three on 10 and on 14, 32 runs
  of 360 events per unit under each law. Every part is joined by pairs
  of the medium. At `kappa = 0.1` the parts of several units hold two or
  three units, and one of them five, with the slowest unit at 0.87 of
  its rhythm or above, and one run ends with no such part. At
  `kappa = 0.3` they hold up to eight units of a ring and eleven of a
  regular medium, with the slowest at 0.76 or above. Units refuse over
  the last sixth in two runs without the gate and in two under it, all
  four on the regular media at `kappa = 0.3` and a share of one. The
  parts under the gate have the sizes of those without it in 28 runs.
  On splits of six and of eight units, the law on the parts has the
  instants of the law on the units within `1e-12` where the split is
  equitable outward, and departs from them where it is not.
- Seen on the same media with the protocol of the first reading, in six
  runs that tried its machinery. The shaped law gives every rhythm
  within 0.2 percent in five. In the sixth, a ring of 10 units at
  `kappa = 0.1` that ends in one part of three units and seven single
  units, one rhythm is off by 1.8 percent, and the units there run up to
  3 percent above their rhythm alone.
- Seen in the engine, on a ring of 6, a ring of 8 and a regular medium
  of 8 units over twelve periods, without the gate and under it: the
  instants, the decisions, the words and the counts of the exact model,
  and its relations within `7e-9`. On two settled rings of 8 and of 10
  the law on the remesh has the instants of the exact shaped law within
  `8e-9`, gives the rhythms of the parts within 0.17 percent, and no two
  domains group.

**Outcome of the cases in the engine.** The eight formations and the two
cases of the remesh ran once and none broke.

| Regularity | Outcome |
| --- | --- |
| N0. The engine runs the law | **Held.** In the eight formations the research law has the instants of the exact model, 92 to 311 of them, its 5686 decisions and its words, and its relations within `3e-9`. Under the gate the counts agree in the four: 50, 164, 19 and 313 relations raised, 9, 135, 6 and 220 lowered, and 21, 37, 12 and 50 kept. In the two cases of the remesh R1, R2 and R3 hold. |

Recorded. In case A the settled ring holds parts of 5, 4, 2 and 1
units, whose levels stand 21, 22, 9 and 0 percent above that of a unit.
The law on the remesh has the 51 instants of the exact shaped law within
`2e-8` and gives the rhythm of every part within 0.10 percent, and the
relation of two domains differs from the sum of the relations of their
units by 0.007 of their full conductance. In case C the ring ends in one
part of two units and ten single units, so that case says little: the
remesh is nearly the medium. Under the gate the grammar refuses no
Dissonance in the four formations.

**Outcome of the grid.** Both readings ran once: 288 runs each, none
broken. Without the gate 271 runs are viable and 257 are in scope for
the shaped law.

| Regularity | Outcome |
| --- | --- |
| N1. The runs settle | **Held.** No unit refuses over the stretch in 270 runs of 288, where nine in ten are 260: every run at `kappa = 0.1` and 126 of 144 at 0.3. |
| N2. A part holds close rates | **Held**: 285 runs of 286. The exception does not settle, and its slowest unit stands at 0.749 of its rhythm. |
| N3. Parts of disparate rhythm are unrelated | **Held**: 142 runs of 143. In the exception a part of two units does not emit as one over the stretch. |
| N4. A part is joined by the medium | **Held** in the 288 runs, and in the 288 under the gate. |
| N5. A domain is a unit with a level of its own | **Failed.** The shaped law gives every rhythm within 0.01 in 172 runs of 257, where nine in ten are 232. |
| N6. The rule joins neither everything nor nothing | **Held** in the eight cells. No part of several units in 2 runs of 36 on the ring of 12 at `kappa = 0.1`, one part of all units in 2 on the regular medium of 20 at 0.3, and neither in the other cells. |
| N7. No unit is captured | **Held.** U4a refuses no Dissonance in any run, over the last window or before it. |
| N8. The gated law settles | **Held.** No unit refuses over the last window in 271 runs of 288: every run at `kappa = 0.1` and 127 at 0.3. |
| N9. The same organization under the gate | **Failed.** The parts are those of the law without the gate in 154 runs of 288, where nine in ten are 260. |

By the declared readings N1, N2 and N3 hold and N5 fails: the
organization does not hold on these media as on the complete ones, and
what fails is that a domain be a unit with a level of its own. N7 and N8
hold: the gate captures no unit and leaves the runs settled.

Recorded.

- **Sizes.** A run ends with 7.7 and 13.6 parts on the rings of 12 and
  of 24 and with 10.1 and 22.4 on the regular media of 20 and of 40,
  against 3.1 and 2.5 on the complete media of 12 and of 24 at the same
  conductances. The parts of several units hold 48 units in a hundred at
  `kappa = 0.1` and 79 at 0.3, against 92 and 99. The largest part holds
  9 units at 0.1, and 36 of 40 at 0.3.
- **The wave.** At `kappa = 0.1` the slowest unit of a part stands at
  0.92 and 0.91 of its rhythm or above on the two rings and at 0.84 and
  0.89 on the two regular media, where the stepping solved above gives
  0.89, 0.90, 0.81 and 0.82. At 0.3 it stands at 0.75 to 0.77, the bound
  of the gate of Mutation.
- **The shaped law.** It gives every rhythm in 51 runs of 70 and 44 of
  65 on the rings, and in 47 of 64 and 30 of 58 on the regular media; in
  92 of 122 at `kappa = 0.1` and 80 of 135 at 0.3. Its median error of a
  rhythm is 0.55 percent, and its worst rhythm lies within 2 percent in
  201 runs and within 5 in 245. It gives the ratios too in 75 runs.
- **The outside of a part.** The units of a part differ in their
  relations with a unit outside that has a pair with several of them by
  more than `1e-6` of `kappa` in one run, by 0.0075.
- **What does not settle.** The 18 runs are at `kappa = 0.3`, 16 of them
  at a share of one, with 3 to 450 breaks over the stretch, 2,000 in one
  and 8,216 in another. Under the gate 17 runs do not settle, 16 at a
  share of one, and 11 of them are among the 18. Of the 270 runs that
  settle without the gate, 264 settle under it.
- **Under the gate.** Close rates in 286 runs of 286 and disparate
  parts unrelated in 144 of 144. The grammar admits the 19,131 breaks,
  all at `kappa = 0.3`, and refuses 1,021 Dissonances of 7.7 million, all
  by U2. The gate keeps from falling 3.6 million relations of 12.2
  million: 29 in a hundred.
- **The parts under the gate.** They are those of the law without it in
  52 and 37 runs of 72 on the rings and in 38 and 27 on the regular
  media; in 85 of 144 at `kappa = 0.1` and 69 at 0.3. In the 134 runs
  that differ, the fewest units to move are 1 in 70 runs, 2 in 26 and 3
  to 17 in 38, with a median of 1: in all, 328 units of 6,912. The gated
  parts are unions of the others in 66 runs, the reverse holds in 31,
  and neither in 37.

Of the statements made before the runs: N0, N4 and N7 held as expected,
and so did N1, N2, N3, N6 and N8. R1 was not known and holds in the case
that says something. N5 and N9 were not known, and both fail.

**Read after the runs, and no declared regularity.**

- **The shaped law misses where neighbors stay related.** Where the
  largest relation of two parts that have a pair stays below 0.05 of its
  full conductance, the law gives every rhythm in 25 runs of 25. Between
  0.05 and 0.2 it does in 68 of 98, and above 0.2 in 79 of 134. That is
  the fourth statement of Proposition 45: the units at the boundary of a
  part carry its exchange with the outside.
- **Part by part the law is nearer.** It gives the rhythm of 1,062 parts
  of several units of 1,171 within one percent, with a median error of
  0.19 percent, and of 2,093 single units of 2,158. In the 85 runs that
  fail, the worst rhythm is that of a part of several units in 66. On
  the complete media at the same conductances it gives every rhythm in
  105 runs of 107.
- **The refusals moved to a share of one.** On the complete media, at
  these conductances, four of the six runs that do not settle stand at
  the share of 0.01. Here 16 of 18 stand at a share of one, where a
  relation is written whole at each emission. Why was not derived.
- **A ring under the gate can end as one part.** In two runs of the
  ring of 12 at `kappa = 0.3` the law without the gate ends in three
  parts and the gated law in one part of the 12 units.

**What this decides.**

- **The organization of the units holds on these media.** The runs
  settle, a part holds close rates, parts of disparate rhythm are
  unrelated, and every part is joined by pairs of the medium, on two
  rings and two regular media at two sizes each.
- **The medium sets what a domain holds.** A unit is opened through its
  pairs, so a domain holds less than on a complete medium, whatever its
  size: at `kappa = 0.1` half of the units end alone.
- **A domain is a unit of the same law only where its boundary carries
  little.** Proposition 45 says where the law on the remesh is exact, a
  split of equal units that is equitable outward, and the runs follow
  it: the reduced law gives the rhythms where the parts hold little
  relation with their neighbors and misses them in a third of the runs.
  The remesh, the function given to Recursivity, is therefore a result
  for complete media and for parts whose boundary carries little. A
  reduced unit that keeps its boundary is not derived here: the
  [next section](#floor-rule-boundary) derives two and reads them.
- **The grammar reads no medium.** No unit is captured, and the gated
  law settles where the law without the gate does, in all but six runs.
- **The gated law is another law here too.** Its parts are those of the
  law without the gate in 154 runs of 288, against 103 of 144 on the
  complete media, and where they differ one unit changes part in the
  median.
- **Limits.** Two rings and two regular media of degree three, of 12 to
  40 units, with the rates in the order of the units and two
  conductances. In the engine, formations of 12 units and two remeshes.
  Lattices, media with hubs and sizes above 40 were not run. The parts
  of the law without the gate come from the first reading.

<a id="floor-rule-boundary"></a>
## The unit that carries a domain on a medium of few pairs

The [reading on media that are not complete](#floor-rule-medium) left a
failure of its own: the remesh that gives a domain one form and a level
misses the rhythms in a third of the runs, and by Proposition 45 the
units at the boundary of a part carry its exchange with the outside.
This section derives what a part holds beside its content, states the
unit that keeps it, and reads the same grid with that unit. The
[tests](../tests/operators/test_floor_boundary_units.py) use a
[module](../tests/operators/_floor_boundary_units.py) that owns the
forms, the reduced laws and the reading.

Write `h` for the heights of the forms of the units of a part `A` above
the sink, `R` for the diagonal of their rates, `K` for the relations
inside the part, held, `Lambda` for the Laplacian of `K` and
`G = R (I + Lambda)`. The content `h_A` counts every unit by its inverse
rate, and the *offset* of a unit is `d_i = h_i - h_A`.

**Proposition 46 (the forms of a part, and the unit that keeps them).**
Take the law of the steps above on any medium.

1. *The forms of a set that emits as one.* With no relation outside, a
   part that emits as one at every period `P` holds, at the time `tau`
   since its last emission, the heights

   `h(tau; P) = exp(-G tau) (I - exp(-G P))^(-1) X 1`,

   and any other state of it comes nearer to them at every emission, by
   the factor `exp(-r P)` or less with `r` its slowest rate. They are a
   function of the two numbers of the memory of Proposition 38. At the
   period of its rest alone they are the forms of that rest. Units of one
   rate hold one form.
2. *The rows.* The outflow of a unit `i` of `A` is

   `q_i = h_A + d_i + sum_{j in A} K_ij (d_i - d_j) + sum_{u outside A} b_iu (h_A + d_i - h_B(u) - d_u)`,

   with `B(u)` the part of `u`, and the content of `A` falls at `r_A`
   times the sum of the rows of its units. The part emits at the first
   instant at which one of those rows is at the level of a unit. The law
   on the units is a law on the contents and the offsets, and it reads no
   level of a part.
3. *What moves the offsets.* For a part of one rate `r`,

   `d' = -r (I + Lambda + Pi C) d - r Pi f`, with `f_i = sum_{u outside A} b_iu (h_A - h_u)`,

   `C` the diagonal of the relations of each unit with the outside and
   `Pi` the removal of the mean. No emission of the part moves them.
   With one relation on every pair between two parts and one form in
   every part outside, `Pi f` vanishes exactly where every unit of `A`
   has as many pairs with each other part: the split that is equitable
   outward. Elsewhere the relations with the outside move the offsets at
   first order. Alone, they relax at rates between `r` and `r` times one
   plus the largest eigenvalue of `Lambda`, and the content falls at
   `r`: no rate separates them.
4. *The answer of a unit of the boundary.* When a unit outside rises,
   the row of a unit related to it by `b` falls by `b X`. To first order
   in the relations and for equal rates, a time `t` later that row
   stands at `-b X exp(-r t) (1 - r t)` from its course: the form of the
   unit answers, and after one period of a unit alone the fall is
   undone. The mean of the rows of a part of `n` units stands at one
   `n`-th of that.
5. *The unit that keeps its forms.* Let a part be one unit whose content
   moves by the second statement with the offsets of the first, read at
   the time since its last emission and at the period that it holds. It
   emits when the first of those rows is at the level of a unit, every
   unit of it rising, and it holds its relations and its memory as in
   Proposition 41. That law is the law on the units where every part is
   one unit, for a part with no relation outside that holds the period
   of its rest, and for parts of equal units under a split that is
   equitable outward. Elsewhere it leaves out the answer of the offsets
   to the relations with the outside: in it the row of the fourth
   statement stands at `-b X exp(-r t) (1 - r t / n)`.
6. *The free boundary.* Leave as units the units of a part that have a
   pair of the medium outside it, and let what is left of the part be
   one unit that reads the offsets of the whole part. That law is the
   law on the units in the cases of the fifth statement, and the offsets
   of the units of the boundary are variables of it. It leaves out the
   answer of the offsets inside to the units of the boundary.

*Proof.* (1) Between two emissions `h' = -G h`, and each emission adds
`X` to every unit: the heights after an emission are the fixed point of
`h -> exp(-G P) h + X 1`. `G` is `R^(1/2) S R^(-1/2)` with
`S = R^(1/2) (I + Lambda) R^(1/2)` symmetric and not below `r` times the
identity, so that map contracts by `exp(-r P)` in the norm that weighs
every unit by its inverse rate. With one rate `G 1 = r 1`. (2) Put
`h_i = h_A + d_i` in the row of a unit. The content is that of
[Proposition 36](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-domains).
(3) `d' = Pi h' = -r Pi q`, and `Pi` leaves `Lambda d` and `d` as they
are. An emission of the part raises every unit of it by `X`. With one
relation `beta_AB` on every pair and one form `h_B` outside,
`f_i = sum_B beta_AB n_i^B (h_A - h_B)` with `n_i^B` the pairs of `i`
with `B`. (4) For two units of rate `r` related by `b`, the sum of
their departures falls at `r` and their difference at `r (1 + 2 b)`:
the form of the unit that did not rise stands `X b r t exp(-r t)` above
its course to first order, and its row at that less `b X exp(-r t)`. A
relation inside the part adds terms of second order. (5) With one unit
in every part there is no offset. For a part alone the forms of the
first statement solve the law of its units, and the first of its rows
reaches the level at the period of its rest. Under a split that is
equitable outward the offsets vanish and the rows of a part are one
row, which is the fifth statement of Proposition 45. In the kept unit
the form of the unit of the fourth statement moves with the content,
which takes one `n`-th of the answer. (6) The forms of the whole part
solve the law of its units, with or without the units of the boundary
as units.

**Solved without a run.** The offsets of an arc of a ring at rest
alone, just before it emits, over a rise `X`, with rates that step down
by 0.0273 from one unit to the next, the stepping of the ring of 12
units whose rates fall by 0.3:

| Arc | `kappa = 0.1` | `kappa = 0.3` |
| --- | --- | --- |
| 2 units | -0.011 and 0.011 | -0.008 and 0.008 |
| 3 units | -0.024, -0.001 and 0.024 | -0.020, -0.001 and 0.020 |
| 5 units | no rest as one | -0.050 to 0.049 |
| 8 units | no rest as one | -0.101 to 0.103 |

A rhythm moves by one percent when the level of a part moves by about
0.009 of a rise, so these offsets are not small. The fastest unit
stands lowest: it is the one that reaches its level. At `kappa = 0.3`
the content of the arc then stands 2.1, 4.5, 9.6 and 18.5 percent above
the level of a unit, which is the level of a part of Proposition 40. At
twice the stepping the offsets of an arc of 5 reach 0.11 of a rise.

The offsets of an arc of equal units relax at these rates, over the
rate of a unit: 1.2 for two units at `kappa = 0.1` and 1.6 at 0.3; 1.1
and 1.3 for three units at 0.1, 1.3 and 1.9 at 0.3; from 1.007 to 1.39
for twelve at 0.1 and from 1.02 to 2.18 at 0.3. The content falls at
one. At `kappa = 0.3` the slowest offset of an arc of twelve loses,
over one period, two percent more than the content does.

The answer of the fourth statement, over `b X`, at a quarter, a half,
one and one and a half periods of a unit alone after the rise: -0.58,
-0.30, 0 and 0.11. A unit that keeps its forms in a part of three
reads -0.71, -0.51, -0.25 and -0.11, and the remesh with one level
-0.19, -0.10, 0 and 0.04.

**What the proposition gives, before any run.**

- **A part holds more than a level.** The forms of a set that emits as
  one are a function of its memory: the time since its last emission
  and its period. The level of a part of Proposition 40 follows from
  them and is no datum of its own.
- **Where the outside moves a part.** It moves the offsets through the
  pairs that its units do not share evenly: nothing on a complete
  medium, and everything that an arc exchanges on a ring.
- **No rate makes the offsets follow.** They relax at the rate at which
  the content falls, to within the relations inside the part. A domain
  does not forget its boundary faster than it emits, so no unit with one
  number for a domain is the law at first order in its relations with
  the outside.
- **Two units, and what each leaves out.** The unit that keeps its
  forms is one unit for a domain and gives the fall of a row at the
  instant of a rise outside, not the answer of the form, which is of the
  size of that fall after one period. The free boundary keeps that
  answer and is one unit only for what a domain has inside.
- **What the remesh has to carry.** For the unit that keeps its forms a
  domain carries, beside what Proposition 41 gives it, the rates of its
  units and the pairs of the medium inside it. The research law of the
  engine does not run that unit: its remesh is that of Proposition 41.

**The reading, declared before any run.** The reading without the gate
of the [grid of media that are not complete](#floor-rule-medium), 288
runs, repeated with three laws that start from the opening of the
stretch of each run and last that stretch, beside the remesh with one
level of the first reading.

- *The kept law*: every part is one unit that keeps its forms, by the
  fifth statement.
- *The free law*: the units of a boundary stay units, by the sixth.
- *The control*: every unit is one part. It is the law on the units,
  from the same opening, by the model of the kept law: the same law in
  another arithmetic.

A run counts when it is in scope for the remesh with one level and that
remesh has a run on it: 257 runs in the first reading. A run is called
*sensitive* when the control gives a rhythm more than 0.001 away from
the first computation, or a part that does not emit as one.

| Regularity | Criterion |
| --- | --- |
| B1. A domain that keeps its forms is one unit | The kept law gives the rhythm of every part within 0.01, in at least nine of ten runs that count. |
| B2. With its boundary free | The free law gives the rhythm of every part within 0.01, in at least nine of ten runs that count. |
| B3. The stretch is that of the first reading | In every run the parts and the rhythms of the exact stretch are those of the first reading, and the remesh with one level gives every rhythm in the same 172 runs. |

B1 and B2 are also read over the runs that are not sensitive. Recorded
with no criterion: the errors of each law, by medium, `kappa` and share;
the ratios that it keeps; the units of each law over the units of the
medium; the runs in which the free law has a piece of several units;
the emissions at which the units of a piece at their level do not open
the rest of it; the kept law against the remesh with one level, run by
run; and the sensitive runs.

The readings decide the question as follows. With B1 a second level
holds on these media with one unit for a domain. Without B1 and with B2
the units of the boundary of a domain have to stay units, and the
second level is that of what a domain has inside. Without either, what
fails is named. A regularity that fails over the runs that count and
holds over those that are not sensitive is reported as both.

**Stated before the runs.**

- B3 is expected: the exact models hold no chance.
- B2 is expected to hold. B1 is not expected over the runs that count,
  and over those that are not sensitive it is not known.
- The sensitive runs are expected at a share of one. Their number is
  not known.
- The free law is expected to keep nine units in ten: on these media
  few units have every pair inside their part.
- Seen before the declared runs, on media outside them: rings of 8, 10
  and 16 units and regular media of degree three on 10, 14 and 30, 56
  runs by the protocol of the reading, 51 of them in scope. The remesh
  with one level gives every rhythm in 36, the kept law in 44, the free
  law in 50 and the control in 50. Five runs are sensitive, all at
  `kappa = 0.1`, a share of one and stepped rates: in four the control
  moves a rhythm by 0.14 to 0.54 percent, and in one it breaks a part.
  Over the 46 others the kept law gives every rhythm in 42 and the free
  law in 46. The kept law has a median error of 0.24 percent and a
  largest of 2.1, it is nearer than the remesh with one level in 37
  runs and farther in 14, and it misses 6 of the 22 runs on the two
  larger media. It takes 442 units for 808, and the free law 746.
- Seen there too, and not declared. With the forms of the rest alone
  read at the stage of a part, in place of those of the period that it
  holds, the kept law gives every rhythm in 27 runs of 29 against 28.
  The remesh with one level on the split of the free law has no level
  in one run of 29 and misses another, where what is inside a part
  holds six units and its pieces do not emit as one. A piece that reads
  only its own forms misses 3 runs of 29, by 1 to 2 percent.
- Seen on the same media, in three runs that tried the model: on single
  units it has the 3000 events of the exact stretch within `1e-11` in
  two, and in the third, a sensitive run, it departs from them after
  470 events.

**Outcome of the reading.** The 288 runs ran once, each under the four
laws, and none broke. The 257 runs that count are those of the first
reading, and 15 of them are sensitive.

| Regularity | Outcome |
| --- | --- |
| B1. A domain that keeps its forms is one unit | **Failed over the runs that count, and held over those that are not sensitive.** The kept law gives every rhythm within 0.01 in 229 runs of 257, where nine in ten are 232, and in 224 of the 242 that are not sensitive, where nine in ten are 218. |
| B2. With its boundary free | **Held.** The free law gives every rhythm in 252 runs of 257, and in the 242 that are not sensitive. |
| B3. The stretch is that of the first reading | **Held.** The parts are those of the first reading in the 288 runs and the rhythms in the 257 that count, and the remesh with one level gives every rhythm in the same 172. |

By the declared readings, over the runs that count B1 fails and B2
holds: the units of the boundary of a domain have to stay units, and
the second level is that of what a domain has inside. Over the runs
that are not sensitive B1 holds at its bar. Both are reported, as
declared. The kept law gives every rhythm in 57 runs more than the
remesh with one level, and it misses nine in ten of the runs that count
by three runs.

Recorded.

- **The errors.** The largest error of a rhythm in a run has a median
  of 0.55 percent under the remesh with one level, of 0.20 under the
  kept law and below 0.001 under the free law. It lies within 2 percent
  in 201, 243 and 254 runs, and within 5 in 245, 249 and 256.
- **Run by run.** The kept law is nearer the exact rhythms than the
  remesh with one level in 223 runs and farther in 33. It gives every
  rhythm in 63 of the 85 runs that the remesh misses, and it misses 6
  of the 172 that the remesh gives.
- **By medium, `kappa` and share.** The kept law gives every rhythm in
  68 runs of 70 and 56 of 65 on the rings, and in 56 of 64 and 49 of 58
  on the regular media; in 110 of 122 at `kappa = 0.1` and 119 of 135
  at 0.3; in 57 of 69 at a share of one, 85 of 95 at 0.1 and 87 of 93
  at 0.01. The free law misses 3 runs on the ring of 24 and 2 on the
  regular medium of 20.
- **The ratios.** The remesh with one level gives the ratios too in 75
  runs, the kept law in 129, the free law in 241 and the control in
  247.
- **The units of each law.** The kept law takes 3,329 units for the
  6,000 of the runs that count, and the free law 5,471: nine in ten.
  The free law has a piece of several units in 81 runs, the largest of
  28 units, and gives every rhythm in 78 of them.
- **Emissions that the units at their level do not open.** A piece
  emits whole when its first unit is at its level. The units at their
  level do not open the rest of it at 232 emissions of the kept law, in
  12 runs, and at 29 of the free law, in one run.
- **The sensitive runs.** 15 runs: 14 at `kappa = 0.1` and 14 at a
  share of one. In 14 the control moves a rhythm by 0.19 to 3.0
  percent, and in one, where units refuse over the stretch, it breaks a
  part. The control gives every rhythm within 0.01 in 253 runs: in 4
  the law in another arithmetic misses the criterion by itself. The
  free law misses those 4 and one more.

Of the statements made before the runs: B3 and B2 held as expected. B1
was not expected over the runs that count, and it fails there. Over
those that are not sensitive it was not known, and it holds. The
sensitive runs stand at a share of one as expected, all but one. The
free law keeps nine units in ten, as expected.

**Read after the runs, and no declared regularity.**

- **The sensitive runs are sensitive in the law.** The exact stretch of
  45 runs was run again from its opening with `1e-12` added to the form
  of one unit. In the 15 sensitive runs a rhythm moves by 0.05 to 1.1
  percent, and every part still emits as one. In 15 runs in which the
  control has the rhythms to nine digits it moves by `1.4e-10` or less.
  In 15 of the 41 runs between the two it moves by `1.5e-11` to 0.18
  percent, by more than `1e-6` in 9: the growth of a difference is
  graded, and no bar separates two kinds of run. Where a difference
  grows, a rhythm read over a stretch of 300 events per unit is fixed
  no better than that difference moves it, whatever law is set against
  the exact one.
- **What the control adds at the end of a stretch.** In two runs in
  which the exact stretch moves by `6e-9` or less, the control differs
  by `2e-6` and `4e-5`. It has the events of the stretch with the same
  units, its instants drift from them by `1e-8` and `3e-6`, and it
  leaves out the last event, which the stretch has at its end. The part
  that emits there reads one emission fewer, and its periods are not
  all equal.
- **Where the kept law misses.** Over the runs that are not sensitive
  it misses 18: 15 at `kappa = 0.3`, and 12 of those on the ring of 24
  and on the regular medium of 40, where it gives every rhythm in 27
  runs of 32 and in 25 of 32. In the six other cells of medium and
  `kappa` it gives every rhythm in 94 runs of a hundred or more. Nine
  runs in ten lie within 0.85 percent and 231 of the 242 within 2, and
  the four largest errors are 21, 10, 9 and 9 percent. The worst rhythm
  is that of a single unit in 9 of the 18.
- **A unit that follows without emitting as one.** The largest error
  is on the ring of 24 at `kappa = 0.3` and a share of one. A single
  unit of rate 0.885 stands between a part of three units and a single
  unit, keeps 0.99 and 0.97 of its full conductance with them, and
  emits at a rhythm of 1.133, where they emit at 1.134 and 1.135,
  without emitting as one with either. Under the kept law and under the
  remesh with one level it keeps 0.06 of it or less and runs at 0.89,
  near its rate. The free law has every rhythm of that run within 0.04
  percent.
- **Parts that stay related at one rhythm.** In 22 runs, 9 of them
  sensitive, 34 pairs of parts keep more than 0.9 of their full
  conductance without emitting as one. The rhythms of 33 of those pairs
  agree within 0.5 percent, and of 25 within 0.1. In the 13 such runs
  that are not sensitive the remesh with one level gives every rhythm
  in 6, the kept law in 11 and the free law in 13.
- **The relations of the parts.** Over the runs that are not
  sensitive, the largest difference of a relation of two parts from
  that of the exact stretch, over its full conductance, has a median of
  0.021 under the remesh with one level, of 0.009 under the kept law
  and below 0.0001 under the free law, and it lies within 0.05 in 165,
  217 and 242 runs. The pairs of parts that keep more than 0.01 of
  their full conductance are those of the exact stretch in 216, 219 and
  240 runs, and in 240 under the control.
- **The free law where it reduces.** In the 74 runs that are not
  sensitive in which it has a piece of several units, it gives every
  rhythm within 0.38 percent, with a median error of 0.002, where the
  kept law gives every rhythm in 66 and the remesh with one level in
  47. It takes there 1,220 units for 1,728: seven in ten.

**What this decides.**

- **A domain holds its forms, and they are a function of its memory.**
  By Proposition 46 a domain needs no datum beside the memory of
  Proposition 38, the rates of its units and the pairs of the medium
  inside it. Its level follows from them.
- **One unit for a domain is an approximation on these media.** With
  its forms kept it gives every rhythm in 229 runs of 257, against 172
  with a level alone, with a median error of 0.2 percent. It passes the
  declared bar over the runs that are not sensitive and misses it by
  three runs over those that count. Where a unit follows its neighbors
  without emitting as one with them it misses by up to a fifth of a
  rhythm.
- **What can be taken as one unit is the inside of a domain.** With
  the units of its boundary left as units the law gives every rhythm
  within 0.4 percent in every run that is not sensitive, and it takes
  nine units in ten. On these media a domain is mostly boundary, so the
  remesh, the function given to Recursivity, reduces little with the
  boundary free and is an approximation with one unit for a domain.
- **What one unit lacks is the answer of its forms.** By the third and
  fourth statements the forms of the units of a boundary answer the
  outside at the rate at which the content falls. A unit that answers
  the memory of its neighbors is not derived.
- **Some runs do not fix their rhythms.** In 15 runs of 257 a
  difference of rounding grows to a tenth of a percent of a rhythm or
  more, and in 4 to more than one percent. A reading of rhythms on
  these media has to set those runs apart, as this one does. The
  [next section](#floor-rule-difference) derives which rule of the law
  makes a difference grow.
- **Limits.** The four media and the 288 runs of the first reading,
  with every law started from the opening of a settled stretch and its
  parts given: neither unit was run while a medium forms, and neither
  is stated for a domain that gains or loses a unit. Every run uses
  exact models. The research law of the engine runs neither unit, and
  its remesh is that of Proposition 41.

<a id="floor-rule-difference"></a>
## What a settled run fixes: the passage of a difference

The [reading of the unit that carries a domain](#floor-rule-boundary)
found runs in which the same law, computed in another arithmetic, gives
other rhythms. This section derives how a difference between two runs
passes through each rule of the law, says what that passage leaves a
settled run to fix, and reads the grids with a twin of every stretch.
The [tests](../tests/operators/test_floor_difference_passage.py) use a
[module](../tests/operators/_floor_difference_passage.py) that owns the
passage, the twin and the reading.

Take two runs of the law that make the same emissions in the same
order, and call *events* the instants at which units emit, in that
order. The *age* `a_i` of a unit is the time since its last emission,
so that its stage is `theta_i = a_i / P_i` with `P_i` the period that
it holds. For an event write `D h`, `D b`, `D a` and `D P` for the
heights, the relations, the ages and the periods of the second run less
those of the first, each read at the instant that the event has in its
own run, and `D t` for the difference of that instant. `R` is the
diagonal of the rates, `Lambda` the Laplacian of the relations,
`q = (I + Lambda) h` holds the rows of the units and
`G = R (I + Lambda)`, so that between two events `h' = -R q = -G h`.

**Proposition 47 (the passage of a difference).** Take the law of the
steps above on any medium, and two runs of it that are close.

1. *The flow.* Over the time `tau` between two events of the first run,
   with the relations held, a difference of the forms and of the
   relations becomes

   `v = exp(-G tau) D h + K D b`, with `K D b = -int_0^tau exp(-G (tau - u)) R (D Lambda) h(u) du`.

   In the norm that weighs every unit by its inverse rate
   `exp(-G tau) D h` is smaller than `D h` by `exp(-r tau)` or more,
   with `r` the slowest rate: by `1/e` or more over one period of the
   slowest unit alone.
2. *The emission at the level.* The unit `i` whose row reaches the
   level sets the instant, and the second run reaches it later by

   `D tau = -(c . v + sum_j D b_ij (h_i - h_j)) / (c . h')`,

   with `c` the row of `i` in `I + Lambda` and `c . h'` the rate at
   which the row of `i` falls. At the event `D h = v + h' D tau`, and
   every age and `D t` have gained `D tau`. The part of a difference
   that lies along the fall of the forms leaves them and becomes a
   difference of instant. What stays of `v` is larger than it by at
   most `1 / |cos|`, the cosine of `c` with the rows `q` when every
   unit counts by its rate. When several units stand at their level at once
   the first of them sets the instant: `D tau` is the least of theirs.
3. *The wave.* The units that an emission opens rise at its instant,
   and no time passes between the rises of one instant. The differences
   at the event are those before its rises, and a unit that was opened
   holds no instant of its own. The units of a set that emits as one
   hold one difference of age, and one of period when they take it.
   This holds while the difference is smaller than the margin by which
   each unit was opened or was not.
4. *The write.* A relation written at the share `epsilon` toward
   `kappa` times the weight `w` of two stages and two periods passes

   `D b -> (1 - epsilon) D b + epsilon kappa D w`.

   The stage of a unit moves by
   `D theta_i = (D a_i - theta_i D P_i) / P_i`. Inside the quarter turn
   the weight of two stages falls by four times what their distance
   gains, and beyond it it does not move. The weight of two periods
   does the same with the share by which the shorter falls short of the
   longer. Two units at one stage, or holding one period, stand at a
   corner of the weight: it falls whichever of them moves, by the size
   of the difference of what moved. Two units that emitted as one and
   took one period pass nothing.
5. *The period.* A unit that takes its period takes the difference of
   its age, `D P = D a`. A unit that keeps its own period passes none.
   Either way its age starts again without a difference.
6. *What no rule moves.* When the second run is the first one delayed,
   every difference at an event is zero and `D t` is the delay, for
   good. A set that holds no relation outside it holds a delay of its
   own.

*Proof.* (1) The row of the forms is linear in them, and a difference
of the relations adds `-R (D Lambda) h` to it. `G` is
`R^(1/2) S R^(-1/2)` with `S = R^(1/2) (I + Lambda) R^(1/2)` symmetric
and not below `r` times the identity, as in Proposition 46. (2) At the
time `tau` after its last event the second run has the row of `i` above
its level by `c . v + sum_j D b_ij (h_i - h_j)`, to first order, and
that row falls at `c . h'`. Until the second run emits, its forms move
by `h' D tau`. The map `v -> v - h' (c . v) / (c . h')` projects along
`h'` on the differences that leave the row of `i` at its level, and its
norm is that of the projection that it leaves out,
`|h'| |c| / |c . h'|`. In the norm of the first statement
`|h'|^2 = q^T R q`, the dual norm of `c` is `(c^T R c)^(1/2)`, and
`c . h' = -c^T R q`. With several units at their level the second run
emits when the first of them reaches it. (3) A rise adds `X` in both
runs, and what opens a unit is an inequality. Units that emit at one
instant end with no age and, where they take it, with the age that each
had as its period: equal ages make equal periods. (4) and (5)
differentiate the write and the taking of a period of
[Propositions 38 to 40](#floor-rule-stage). The distance of two stages
and the lag of two periods are absolute values, and each is zero for
units that emitted together twice. (6) A delay moves no form, relation,
age or period at an event, and with no relation between two sets no
term of the first five statements joins them.

The module carries a difference along a run by these statements, in two
ways. A *small* difference is carried by the passage as it stands, which
is homogeneous: brought to a norm of one after every event, the
logarithms of its norms add up to its *growth* over a stretch. A
*sized* difference has the size of the difference between two given
runs: the flow and the emission at the level pass it to first order, a
unit that stood near its level counts with the distance at which it
stood, and the write and the period are read as they are on the moved
stages and periods. In the tests the instants that the passage gives
are those of a second run of the exact model within two percent of what
moved them: for a form moved on rings of six units at two conductances
and two shares, carried small and sized; for a relation, a period and
an age moved; for two equal units at their level together, on either
side of that corner; for a unit a little above its level that comes to
set the instant, which only a sized difference gives; for two sets with
no relation; and for a unit alone, which keeps a difference of instant
and nothing else.

**Solved without a run: a pair that does not emit as one.** Take two
units of one rate with a held relation `b`, the second emitting a share
`phi` of a period after the first. To first order in `b` one cycle
moves that lag to `phi - b A(phi)`, with

`A(phi) = D(phi) - D(1 - phi)` and `D(phi) = (1 - 1/e) (e^(1 - phi) - 1) + 1 - (1 - phi) e^(-phi) - phi e^(1 - phi)`.

`D` is what a unit gains in one cycle from a unit that emitted `phi` of
a period before it. It emits sooner because its level reads the form of
the other, which is the first term, and it falls more slowly while that
form stands above its own, which is the rest. `A` falls from 1.09 at no
lag through 0.49 at a quarter to zero at a half, and its slope lies
between -2.70 and -1.91 at every lag. So the lag closes, and a
difference of lag between two runs is multiplied at every cycle by
`1 + b |A'|`, between `1 + 1.9 b` and `1 + 2.7 b`. A pair enlarges a
difference for as long as it does not emit as one, and the emission as
one erases it: by the third statement the second unit then holds no
instant of its own. In the exact model the lag moves by `-b A` within
five percent at `b = 0.01`, and a difference of lag grows by that
factor within 0.02 at `b = 0.05`. For two equal oscillators that are
reset when they fire and push each other by a pulse, the same was
proved at every phase
([readings](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-passage-of-a-difference-between-two-runs)).

With the relation written at a share of one, `b` is
`kappa (1 - 4 phi)` inside the quarter turn and the factor is
`1 + kappa ((1 - 4 phi) |A'| + 4 A)`. The second term is the write: a
larger lag weakens the relation that closes it. It is the larger of the
two at every lag inside the quarter turn. At `kappa = 0.01` and a lag
of 0.2 one cycle multiplies a difference by 1.030 in the exact model,
where the relation held at the same value gives 1.005.

**What the proposition gives, before any run.**

- **One rule can enlarge a difference of forms.** The flow shrinks it,
  a rise and a wave pass it as it is, and the write and the period move
  no form. Only the emission at the level of a unit can enlarge it. In
  a pair, what it enlarges is the difference of lag of two units that
  do not emit as one, and a unit that was opened has no lag to move.
- **What erases.** The flow erases a difference of forms, at the rate
  of the slowest unit or faster. The wave erases the instant of the
  unit that it opens. The write erases the share of a difference of a
  relation, all of it at a share of one. The refusal of a period erases
  a difference of memory.
- **What returns a difference of instant to the forms.** Two paths: the
  relations that stay between units that do not emit as one, through
  the rows of the second statement, and the write, which reads the
  stages and the periods. The share sets the second path and not the
  first: a slow share lets a relation stand between two parts through
  their whole beat, and a share of one makes it follow their lag.
- **What a run can fix.** No run fixes its instants against a delay:
  by the sixth statement one is kept for good, for every set with no
  relation outside. When every difference at the events dies, the
  second run comes to the first one delayed, set by set, and the two
  have the same rhythms: the run fixes its rhythms. When a difference
  at the events grows, the instants of the two runs part by a share of
  a period, and the rhythm of a part over a stretch is then read with a
  width.
- **The corners.** The passage is not linear at units that stand at
  their level together, at one stage or at one period: a difference
  there passes by one of two sides. A difference smaller than the
  distance to a corner passes on the side of the first run.

**The reading, declared before any run.** The 144 runs on the two
complete media of the
[grammar of the three contracts](#floor-rule-grammar-words) and the 288
runs of the [media that are not complete](#floor-rule-medium), each
read twice: without the gate of the grammar, and with it and
[Coherence after each emission](#floor-rule-coherence-rest). That makes
864 runs. Each is carried to the opening of its stretch as in its grid.

- *The stretch*: the 300 events for each unit of the grids, from that
  opening.
- *The twin*: the same stretch from the opening with every form moved
  by `1e-8` times a share between minus one and one, drawn once for
  each unit. Every form is moved so that what moves a part stands above
  the rounding of two runs.
- *The passage*, for the law without the gate: along the stretch, a
  sized difference from what the twin moves, and four small ones in the
  same direction. One is carried by the whole passage, one without what
  the write reads on the stages, one without what it reads on the
  periods, and one with neither, which holds the relations as the
  stretch wrote them.

The *distance* of a twin at an event is the largest time between the
instant of the event and the instants at which its units make the same
emission in the twin, counted in the emissions of each unit, and the
distance of a twin is the largest over its stretch. A unit alone whose
form moves by `1e-8` emits `3.4e-8` later. A twin *keeps* the instants
of its stretch when its distance stays within `1e-7`, *departs* from
them when it exceeds `1e-5`, a thousand times what moved it, and
*drifts* between the two. A small difference *grows* over a stretch
when the passage multiplies it by more than a thousand.

| Regularity | Criterion |
| --- | --- |
| T1. The passage is that of the law | Without the gate, at every event up to the first at which the twin stands more than `1e-6` away, the difference of instant of the sized difference and the distance of the twin differ by at most 0.02 of that difference, or of `1e-9` when it is smaller, in at least nine runs in ten. |
| T2. The passage names the twins that depart | Without the gate, the small difference of the whole passage grows exactly in the runs whose twin departs, in at least nine runs in ten. |
| T3. At a share of one the write enlarges | Without the gate and at a share of one, the difference with the relations held grows in fewer than one run in ten, and of the runs in which the whole passage grows fewer than one in ten grow without what the write reads on the stages. |
| T4. At a slower share the relations that stay enlarge | Without the gate and at the shares 0.1 and 0.01, of the runs in which the whole passage grows at least half grow with the relations held. |

Recorded with no criterion: the twins that keep, drift and depart, by
medium, `kappa` and share, without the gate and with it; the largest
shift of the rhythm of a part between a twin and its stretch, for the
twins that depart and for the others; the growth of the four small
differences by share; the runs in which several units stand at their
level together; and the slowest approach of a unit to its level.

The readings decide the question as follows. Without T1 the growth is
not the one that the rules of the law give, and the third outcome of
the program is examined: the reading or the derivation is at fault.
With T1 the shares decide between the other two. If at each of the
shares 0.1 and 0.01 at least nineteen twins in twenty keep their
instants, without the gate and with it, a difference dies out below a
share of one and the first outcome holds with that share as its
condition. If at every share more than one twin in twenty departs, a
difference grows at every share and the second outcome holds: a rhythm
is read with a width, and the recorded shifts give it. Anything between
is named as found. T3 and T4 say which rule enlarges at each share.

**Stated before the runs.**

- T1 and T2 are expected to hold, T2 with misses near its bound.
- T3 and T4 are expected to hold. They were first seen on the 45 runs
  below, so they are no prediction for those.
- Twins are expected to depart at every share, most of them at
  `kappa = 0.1`: the second outcome is expected. How many depart on the
  complete media, and with the gate, is not known.
- The largest shift of a rhythm is expected at a few percent, and the
  median of the twins that depart near `1e-4`.
- Seen before the declared runs, on 45 of them. The
  [ninth step](#floor-rule-boundary) read 45 runs of the media that are
  not complete with a twin that moved one form by `1e-12`: 15 runs that
  it called sensitive, 15 between and 15 quiet. The passage was first
  tried on those. With one form moved by `1e-7` it gave the twin within
  one percent in 38. In the 7 others the twin stood, in a part that
  the moved form does not reach, where the rounding of two runs put it:
  in one of them that part held differences of `4e-12` after 58 events,
  which then grew. With every form moved, ten of those runs, the 7
  among them, gave the twin within 0.001. The whole passage grew in 33
  of the 45: in 21 of
  24 at a share of one, 10 of 15 at 0.1 and 2 of 6 at 0.01. With the
  relations held it grew in none of the 24 at a share of one, and in 8
  of the 12 that grow at the slower shares. The stretch of every one
  of the 45 was that of its grid to the last digit. Those runs are
  in the declared count, and the criteria are also read without them.
- Seen before the declared runs, on media outside them: rings of 8, 10
  and 16 units, regular media of degree three on 10 and 14, and
  complete media of 8, 10 and 16, with three draws of rates and one
  start, 144 runs without the gate by the protocol of the reading. T1
  held in 140, with a largest distance of 0.39, and T2 in 142. At a
  share of one the difference with the relations held grew in 1 run of
  48, and of the 12 in which the whole passage grew none grew without
  the stages. At the slower shares the whole passage grew in 19 runs
  and in 15 of them with the relations held; in 2 others it grew with
  the relations held and not as a whole. Twins departed in 12, 9 and
  12 runs of 48 at the shares 1, 0.1 and 0.01, in 31 of 72 at
  `kappa = 0.1` and 2 of 72 at 0.3, in 11 of 54 on the complete media
  and 22 of 90 on the others. The rhythms of the 33 twins that departed
  moved by a median of `1.7e-4` and at most 0.028, ten of them by more
  than 0.001; those of the others by `2e-8` at most. No run had units
  at their level together, and the slowest approach of a level was 0.40
  of that of a unit alone.
- Seen there with the gate, on 22 runs of the rings of 8 and 10 units:
  8 twins departed, 6 drifted and 8 kept their instants, where 5, 8 and
  9 did without the gate.

**Outcome of the reading.** The 864 runs ran once and none broke.

| Regularity | Outcome |
| --- | --- |
| T1. The passage is that of the law | **Held.** The passage gives the twin within 0.02 in 400 runs of 432, where nine in ten are 389, and in 355 of the 387 that were not read before, where they are 349. Its largest distance from a twin is 0.25. |
| T2. The passage names the twins that depart | **Held.** In 417 runs of 432, and in 373 of the 387 that were not read before. In the 15 others the twin departs and the small difference grows by less than a thousand. |
| T3. At a share of one the write enlarges | **Held.** At a share of one the difference with the relations held grows in none of the 144 runs. The whole passage grows in 61 of them, and in none of those without what the write reads on the stages. Without the runs read before: none of 120, and none of 39. |
| T4. At a slower share the relations that stay enlarge | **Held.** At the shares 0.1 and 0.01 the whole passage grows in 119 runs, and in 83 of them with the relations held. Without the runs read before: 75 of 107. |

By the declared rule T1 holds, so the growth is the one that the rules
of the law give, and the shares decide. Twins depart in 63, 66 and 66
runs of 144 at the shares 1, 0.1 and 0.01 without the gate, and in 60,
69 and 66 with it: more than one in twenty at every share. The second
outcome holds. A difference grows at every share, and a rhythm is read
with a width.

Recorded.

- **The twins.** Without the gate 140 twins keep the instants of their
  stretch, 97 drift and 195 depart. With it 170 keep, 67 drift and 195
  depart.
- **By medium.** Without the gate twins depart in 21 and 17 runs of 72
  on the complete media of 12 and 24 units, in 21 and 32 on the rings
  and in 47 and 57 on the regular media of 20 and 40 units. With it:
  13 and 10, 27 and 38, 48 and 59. That is 38 runs of 144 on the
  complete media without the gate and 23 with it, and 157 and 172 of
  288 on the media of few pairs.
- **By `kappa` and share.** Without the gate twins depart in 129 runs
  of 216 at `kappa = 0.1` and in 66 at 0.3, and keep their instants in
  43 and 97. With it 124 and 71 depart, and 59 and 111 keep. At the
  shares 1, 0.1 and 0.01, 67, 41 and 32 twins keep their instants
  without the gate and 71, 51 and 48 with it. On the complete media 7,
  13 and 18 twins of 48 depart without the gate and 3, 6 and 14 with
  it. On the media of few pairs 56, 53 and 48 of 96 depart without it,
  and 57, 63 and 52 with it.
- **The rhythms.** Take for every twin the largest shift of the rhythm
  of one of its parts from that of its stretch. Over the 195 twins
  that depart without the gate it has a median of `1.8e-4`, exceeds
  0.001 in 48 and 0.01 in 13, and is 0.144 at most. With the gate the
  median is `1.6e-4`, 56 and 11 twins exceed those bars, and the
  largest is 0.042. Over the twins that do not depart it is `2.1e-8`
  at most.
- **The growth.** Over a stretch the whole passage multiplies a small
  difference by more than a thousand in 61, 58 and 61 runs at the
  shares 1, 0.1 and 0.01. In the median run it multiplies it by 4.7,
  119 and 192. With the relations held the median is 0.53, 66 and 49,
  without the stages 0.71, 15 and 60, and without the periods 6.2, 39
  and 205.
- **Levels.** In no run do several units stand at their level
  together. The slowest approach of a unit to its level is 0.039 of
  that of a unit alone.

Of the statements made before the runs: the four regularities held, as
expected. T1 passed with 32 misses, nearer its bar than T2 with 15,
where the media outside the grids had 4 and 2 in 144 runs. Twins
depart at every share, as expected, and in nearer one run in two than
the one in four of those media. Two in three of them stand at
`kappa = 0.1`, where those media had 31 of 33. The median shift of a
rhythm is near `1e-4`, as expected. The largest was expected at a few
percent and is 14 percent without the gate. How many twins depart on
the complete media and with the gate was not known: one in four on the
complete media without the gate and one in six with it, and as many
with the gate as without it over the six media.

Three cells of the declared reading are held by tests with the slow
marker: a ring of twelve at a share of one whose twin departs, where
nothing grows with the relations held or without the stages; the same
ring at a share of 0.1 whose twin departs with its relations held; and
one of three parts whose twin keeps its instants. Three more tests
hold the runs of the reading, the distance of a twin and the counts of
the reading on outcomes written by hand.

**Read after the runs, and no declared regularity.**

- **Where the passage misses.** Of the 32 runs that miss T1, 20 are on
  the complete medium of 24 units, and 19 are twins that keep their
  instants. Their distance has a median of 0.028 and exceeds 0.1 in 5.
  Six were run again with the instants of the two runs subtracted
  exactly: the distances are the same, so the sum of the clocks is not
  what misses. In the one whose units all emit as one the difference
  of instant is `3.4e-10`, below the floor of the criterion, and the
  passage leaves the twin by `3e-15` at every event, the residual by
  which the model stands past the level of its leader. In the five
  others the passage stands `1e-10` to `6e-9` from the twin at the
  events that miss. In four of them those are events of a part whose
  own difference of instant is below `2e-9`, ten to a hundred times
  smaller than that of the other parts in two, and in one it changes
  sign there. On the complete medium of 12 units the distance of the
  passage from the twin is `1.5e-15` at the first event, `1e-10` after
  400 and `4.6e-9` after 775, while the difference itself goes from
  `2e-8` to `9e-7`. The same six stretches were run in a second
  arithmetic, with every clock of the memory moved by one constant and
  no form moved. In five of the six the two runs part, by `7e-11` to
  `3.8e-7` over the stretch, and by `1e-9` to `7.5e-9` in every tenth
  of the one in which the passage stands `6.4e-9` from the twin. In
  four of the five runs, what the rounding of the model alone puts
  between two runs has the size of what the passage misses. That the
  rounding is what misses in each was not shown.
- **The runs that miss T2.** The 15 are twins that depart while the
  small difference grows by 70 to 970. Eleven stand within `4e-5` of
  their stretch and nine grow by more than 360: the two bars cut a
  growth that is graded.
- **A run whose units all emit as one keeps its instants.** So do the
  twins of the 34 such runs without the gate and of the 38 with it. Of
  the 394 runs without the gate that have several parts, one at least
  of several units, 106 keep their instants, 95 drift and 193 depart.
- **The parts stay.** In 146 of the 195 twins that depart without the
  gate, and in 151 with it, the events come to differ from those of
  the stretch in order or in units. In no other twin do they. Every
  part emits as one at each of its events, in the stretch and in its
  twin, in 414 runs without the gate and 412 with it. It does in one
  of the two only in 5 runs and 7, and in neither in 13 and 13. All
  but 3 of those 38 runs stand at a share of one.
- **The width of a rhythm by share.** Without the gate the twins that
  depart move a rhythm by a median of 0.0031 at a share of one, of
  `1.6e-5` at 0.1 and of `2.2e-5` at 0.01. They move it by more than
  one emission in the 300 of the stretch in 30 twins of 63, 2 of 66
  and 1 of 66. With the gate the medians are 0.0029, `1.2e-4` and
  `1.8e-5`, in 24 twins of 60, none of 69 and 1 of 66. A rhythm moves
  by more than 0.01 in 24 runs of the 864: 23 at a share of one and
  all on the media of few pairs, in one to three parts of 7 to 34, and
  most in a single unit in 16. Where every part emits as one through
  both runs the largest shift is 0.049 without the gate and 0.042 with
  it. The 0.144 is that of a part of two units that does not.
- **How far the instants part, and when.** The largest distance of a
  twin that departs has a median of 0.08 of the mean time between two
  emissions of a unit, with the gate and without it. It exceeds a
  tenth of that time in 90 twins without the gate and 91 with it, and
  the whole of it in 35 and 35, by up to 14 times. Twins first stand
  beyond `1e-5` in every tenth of the stretch: 39 in the first without
  the gate and 24 in the last three. In the twins that depart the
  small difference grows by a median of 0.061 for each emission of a
  unit, a factor of 1.06.
- **The relations that stay between parts.** The
  [first reading](#floor-rule-medium) of the media of few pairs holds
  the mean relation of every two parts over the stretch, over their
  full conductance. Of its 284 runs with several parts the twin
  departs, without the gate, in 116 of the 159 in which two parts keep
  a fifth of it or more and in 53 of the 56 in which they keep half.
  It departs in 41 of the 119 in which the largest is between 0.01 and
  a fifth, and in none of the 6 in which no two parts keep 0.01. At a
  share of one it departs in 49 of the 51 runs of the first kind and
  in 7 of the 43 others.
- **The gate.** The same run with the gate and without it falls in the
  same class in 300 cases of 432. 43 twins that depart without the
  gate do not with it, and 43 the reverse.
- **Two starts of one cell.** Every cell of the two grids is run from
  two starts. They end in the same parts in 128 cells of 216 without
  the gate and in 141 with it: without the gate in 41, 37 and 50 cells
  of 72 at the shares 1, 0.1 and 0.01, and in 44 cells of 72 on the
  complete media against 84 of 144 on the others. Where the parts are
  the same, every rhythm of the two runs agrees within one percent in
  120 cells and 133. Where they differ, the rhythm of some unit
  differs by a median of 17 percent without the gate and 16 with it,
  and by one percent or less in 2 cells of 88 and 4 of 75. The median
  unit of such a cell differs by 0.12 and 0.20 percent, and of the
  pairs of units that emit as one in either run three in four do in
  both, two in three with the gate. On the ring of 12 units at
  `kappa = 0.3`, a share of 0.1 and stepped rates of a spread of 0.3,
  one start ends in parts of six, five and one units and the other in
  parts of nine and three. Three units emit at 0.846 from the first
  and at 1.000 from the second, and the twin of each run keeps its
  instants. A test with the slow marker holds that cell.

**What this decides.**

- **The growth is that of the law.** The passage of Proposition 47
  gives the twin of a stretch in nine declared runs in ten and names
  the twins that depart. The third outcome of the program is set
  aside: what grows is not made by the reading.
- **A settled run does not fix its instants, at any share.** A twin
  moved by `1e-8` departs from them in 195 declared runs of 432, and
  in 60 to 69 runs of 144 at each share, with the gate of the grammar
  and without it. The second outcome of the program holds. The share
  of a step is no condition under which a difference dies, and no
  bound on it is derived.
- **The share decides through which rule a difference grows.** The
  emission at the level enlarges it, and two paths return it to the
  forms. At a share of one it is the write, through the stages that it
  reads: with the relations held nothing grows in the 144 runs. At the
  slower shares it is the relations that stay between parts that do
  not emit as one. The runs
  that fixed no rhythm stood at a share of one in the reading of the
  [unit that carries a domain](#floor-rule-boundary): there the write
  adds a term of its own, the larger one in the pair solved above.
- **A rhythm is read with a width.** Over 300 events for each unit the
  twin moves a rhythm by more than one percent in 24 runs of 864 and
  by more than a tenth of a percent in 104. Read after the runs, 23 of
  the 24 stand at a share of one. A criterion that reads rhythms to
  one percent stands above that width in every run but one at the
  slower shares, and in 265 runs of 288 at a share of one.
- **What a run was seen to keep.** Read after the runs: every part
  emits as one through the stretch and through its twin in 826 runs of
  864, and through one of the two only in 12. The 72 runs whose units
  all emit as one keep their instants. On the media of few pairs three
  twins in four depart where two parts keep a fifth of their full
  conductance, and none where no two parts keep a hundredth. These
  were read after the runs, and none is a test of a rule.
- **The gate does not tell the two organizations apart.** As many
  twins depart with it as without it, and it moves a run from one
  class to another as often in each direction.
- **Limits.** The six media and the 864 runs of the two grids, a
  stretch of 300 events for each unit, and one twin for each run, with
  one draw and one size of what moves its forms. The passage is of
  first order, it was carried without the gate, and T1 reads it up to
  a distance of `1e-6`. Nothing is stated on a longer stretch: whether
  two runs have the same parts and the same mean rhythms for good was
  not read. A twin starts `1e-8` from its stretch. Two starts of one
  cell, read after the runs, end in other parts in more than a third
  of the cells, with the rhythm of some unit a sixth apart in the
  median: what a medium fixes whatever its start is less established
  than what a run fixes. Every run uses exact models, and the research
  law of the engine is not extended.

<a id="floor-rule-starts"></a>
## What a medium fixes whatever its start

Every grid above read one run for each start and stated its results for
that run. A [twin](#floor-rule-difference) starts `1e-8` from its
stretch, and two starts of one cell end in other parts in more than a
third of the cells. This section derives what a unit beside a faster
set can do, says from it what every organization of a medium shares and
what the start decides, and reads the two grids from six starts that no
earlier reading used. The
[tests](../tests/operators/test_floor_medium_identity.py) use a
[module](../tests/operators/_floor_medium_identity.py) that owns the
edges, the reach and the reading.

Write `q_i` for the row of a unit, `o_i = r_i q_i` for the rate at
which its form falls, and `x = r P` for the *ratio* of a unit of rate
`r` that emits at a period `P`. A unit alone has a ratio of one, and a
unit that a faster set opens has a smaller one.

**Proposition 48 (the two edges of a unit beside a set).** Take the law
of the steps above on any medium.

1. *The row of a unit that rises with its relations.* Between two
   events `q_i' = -o_i - sum_j b_ij (o_i - o_j)`. At an instant at which
   `i` and every unit related to it emit, `q_i` rises by `X`.
2. *What a wave can open.* Let `i` emit at two successive instants a
   time `tau` apart, with no emission of a unit related to it in
   between. Let its relations add to `B`, and those with the units that
   open it the second time to `S`. Then

   `(1 + B) r_i tau >= 1 - ln(1 + (e - 1) S)`.

   By the [gate of Mutation](#floor-rule-mutation) it takes `tau` as
   its period only when `r_i tau >= 3/4`.
3. *The hold edge.* With the second term of the first statement left
   out, a unit that emits at a period `P` with every unit related to it
   has its row at `X / (exp(x) - 1)` before an instant, and the wave
   opens it when

   `x >= x_H(S) = ln(1 + 1 / (1 / (e - 1) + S))`.

   What is left out is of the order of `B` times the difference between
   the outflow of the unit and those of the units related to it.
4. *Apart, the write reads two periods.* Two units of a pair that hold
   the periods `P_s <= P_l` are written a relation of
   `kappa (4 P_s / P_l - 3)` at most, and none when `P_s / P_l <= 3/4`.
   A unit that emits alone holds its own period or little less, so
   beside a set at a ratio `x` the pair reads about `4 x - 3`. Once the
   unit emits with the set and takes its period, the pair reads one.
5. *Two edges.* A unit that emits as one with a set stays so down to
   the hold edge, the larger of `3/4` and `x_H(kappa d)` for `d` units
   that open it. Apart from the set it is related to it by less, by the
   fourth statement. So the ratio from which it comes to emit with the
   set from any start, the *capture* edge, is not below the hold edge,
   and between the two both states are held: the start decides.

*Proof.* (1) `q_i = h_i + sum_j b_ij (h_i - h_j)` and `h' = -o`. A rise
adds `X` to `h_i` and to every `h_j` of the sum. (2) Before the first
instant the row of `i` stood at its level or above. Its own rise adds
`(1 + B) X` to it and the rises of the units related to it take `B X`
at most, so after the instant the row stands at `LEVEL + X` or above.
Until the second instant no relation of `i` is written and the forms of
the other units fall, so `q_i' >= -(1 + B) r_i q_i`. A unit that is
opened stood above its level by `X S` at most, by
[Proposition 45](#floor-rule-medium), hence
`(LEVEL + X) exp(-(1 + B) r_i tau) <= LEVEL + X S`, and
`X = (e - 1) LEVEL` at the adopted sink ratio. (3) With `q' = -r q`
and a rise of `X` at every instant, the row before an instant is the
fixed point of `q -> (q + X) exp(-x)`. The level of a unit is
`X / (e - 1)`, and the wave opens it when its row is within `X S` of
that. (4) The [write](#floor-rule-self-organization) weighs two periods
by `max(0, 1 - 4 (1 - P_s / P_l))` and two stages by one at most.
(5) The third statement gives the first edge. The second is solved
below.

In the tests the row of a unit that emits with its relations rises by
`X` to the last digit, the bound of the second statement holds at every
opening of three runs of a ring of six units, and a pair apart at a
share of one is never written above `kappa (4 x - 3)`.

**Solved: the two edges.** The hold edge of a unit beside one, two and
three units of rate one that open it, with the gate of Mutation left
out. The first number is solved from the state in which the set rests,
and the second is the closed form of the third statement:

| `kappa` | One unit | Two units | Three units |
| --- | --- | --- | --- |
| 0.03 | 0.968, 0.969 | 0.939, 0.939 | 0.911, 0.912 |
| 0.05 | 0.948, 0.949 | 0.902, 0.903 | 0.860, 0.861 |
| 0.1 | 0.901, 0.903 | 0.821, 0.824 | 0.753, 0.758 |
| 0.3 | 0.750, 0.758 | 0.600, 0.613 | 0.500, 0.516 |

The closed form is within 0.008 of the state of rest where `kappa d`
is 0.3 or less. The first column is one less the stepping that a path
holds in the [table of the media](#floor-rule-medium), where one rise
opens the slowest unit. With the gate the edge is not below `3/4`,
which binds at `kappa = 0.3`.

The capture edge is read on a pair of the exact model: a unit of rate
one and a unit of rate `x`, for `x` from 0.70 to 1 by 0.01, run for
6,000 events from one start together and from four starts apart.

| `kappa`, share | As one from the start together | As one from the four starts apart |
| --- | --- | --- |
| 0.1, 1 | from 0.91 | from 0.91 |
| 0.1, 0.1 | from 0.91 | from 0.95 |
| 0.1, 0.01 | from 0.91 | from 0.96 |
| 0.3, 1 | from 0.85 | from 0.85, and from one start of four at 0.84 |
| 0.3, 0.1 | from 0.78 | from 0.90 |
| 0.3, 0.01 | from 0.76 | from 0.90 |

At `kappa = 0.1` and a share of one the pair has one organization at
every ratio read. At the slower shares the start decides between 0.91
and 0.95, and at `kappa = 0.3` between 0.76 and 0.89. At `kappa = 0.3`
and a share of one the start together is not the state of rest, which
exists down to 0.75, and it leaves it below 0.85. Between the edges the
unit apart emits above its own rate, by 0.9 to 1.7 percent at
`kappa = 0.1` and by up to 3.4 percent at 0.3. Two units of one rate
that start more than a quarter turn apart stay apart at every share:
the weight of their stages leaves them unrelated.

**What the edges give on a medium, before any run.**

- **The reach of a leader.** Let a set emit as one behind its fastest
  unit. In the order in which the wave opens them, each of its units
  has a ratio above the hold edge for the units that opened it. So the
  set lies inside the *reach* of its leader: the units that join it one
  at a time, each when its rate over that of the leader passes the hold
  edge for its neighbors already in.
- **What no organization does.** No unit emits as one with a leader
  that does not reach it. The rhythm of a unit lies between its own
  rate and the rate of the fastest unit that reaches it, to the order
  of `kappa`.
- **What every organization does.** A unit that no faster unit reaches
  leads in every organization. The units that it captures, each through
  one neighbor already captured, follow it in every organization when
  nothing faster than that leader reaches them. The module calls those
  units *fixed* and every other unit *free*.
- **What the start decides.** A free unit stands between its own rate
  and its reach. Behind a leader the cut of its set is free between
  the capture edge and the hold edge. Which unit leads below the cut
  depends on where it falls, so the dependence on the start runs down a
  gradient of rates.
- **What moves the edges.** The share moves the capture edge and not
  the hold edge. A share of one leaves a pair at `kappa = 0.1` no ratio
  at which the start decides, and a slower share leaves it 0.91 to
  0.95.
- **What the derivation leaves out.** It takes the rhythm of a set for
  the rate of its leader, reads the capture edge for one relation, and
  gives each edge a slack of 0.01. On the 216 cells of the two grids it
  fixes a third of the units of a cell in the median, 0.21 to 0.54 by
  medium, and every unit in 3 cells. A unit that it calls free can
  still keep one rhythm from every start.

**The reading, declared before any run.** The 216 cells of the grids of
the [complete media](#floor-rule-grammar-words) and of the
[media that are not complete](#floor-rule-medium), without the gate of
the grammar, each from six starts: the seeds 2 to 7 of the starts of
the grids, of which every reading above used 0 and 1. That makes 1,296
runs. Each is carried to the opening of its stretch as in its grid.
Over the stretch of 300 events for each unit a run records the rhythm
of every unit, between its first and its last emission, and the mean
relation of every pair of the medium.

A unit *keeps one rhythm* in a cell when its rhythms from the six
starts lie within one percent of each other. A cell has *one
organization* when every unit keeps one rhythm, and two runs of a cell
are in one organization when no unit differs by more than one percent
between them.

| Regularity | Criterion |
| --- | --- |
| M1. The reach bounds every rhythm | The rhythm of a unit is at most 1.02 times the rate of the fastest unit that reaches it, in at least 99 in a hundred of the units of the runs. |
| M2. The units called fixed keep one rhythm | At least nine in ten of the units that the derivation calls fixed keep one rhythm. |
| M3. The units that move are called free | At least nine in ten of the units that do not keep one rhythm are called free. |

Recorded with no criterion: the cells with one organization, the
organizations of a cell and the share of its six starts in the most
frequent one; the units that keep one rhythm, by medium, `kappa` and
share, and those of them that the derivation calls fixed; the units
called free that move; the lowest rhythm of a unit over its own rate;
the fixed units within two percent of the rate of their leader; and
the pairs of the medium whose mean relation lies within 0.05 of the
full conductance across the six starts.

The readings decide the question as follows. If at least nine cells in
ten have one organization, the first outcome of the program holds. If
fewer do and M1 to M3 hold, the second holds for what the derivation
fixes: a medium holds several organizations, and they share at least
the fixed units and the reach of the others. The units that keep one
rhythm and are not called fixed are then what is left to derive.
Without M2 or M3 the edges do not give what the organizations share,
and if fewer than half of the units keep one rhythm the third outcome
holds. Anything else is named as found. The law is said to select when
the most frequent organization of a cell holds five of its six starts
or more in at least nine cells in ten.

**Stated before the runs.**

- M1, M2 and M3 are expected to hold, M2 and M3 with less margin than
  on the two starts below.
- Fewer than half of the cells are expected to have one organization,
  and about four units in five to keep one rhythm. The derivation fixes
  a third of the units, so most of what the runs share is expected to
  lie outside what it fixes.
- No selection is expected.
- How the relations of the pairs compare across starts is not known.
- Seen before the declared runs, on the two starts of the grids. The
  [tenth step](#floor-rule-difference) stored 432 runs of these cells
  from the seeds 0 and 1, with the rhythms of their parts. The
  derivation was tried on the 203 cells in which every part emits as
  one in both runs. Of 8,736 rhythms 8,718 lie within 1.02 of the
  reach. Of the 1,523 units called fixed 1,507 have one rhythm from the
  two starts, and of the 453 units that move 437 are called free. Of
  the 2,845 units called free 437 move.
- Seen there, on one cell of the ring of 12 units from a third start,
  the seed 2: a third organization, in parts of eight and four units,
  beside those of six, five and one and of nine and three. The four
  units that the derivation fixes emit at 0.9993, 0.9997 and 1.0019.
- The pair of the table above was read before the declared runs, and
  the capture edges of the derivation are its numbers.

**Outcome of the reading.** The 1,296 runs were made once, between
2026-12-06 and 2026-12-07, and read once. None broke.

| Regularity | Read | Holds |
| --- | --- | --- |
| M1. The reach bounds every rhythm | 28,421 of 28,512 units of the runs. The largest stands at 1.040 of its reach. | Yes |
| M2. The units called fixed keep one rhythm | 1,690 of 1,736 | Yes |
| M3. The units that move are called free | 871 of 917 | Yes |

Every unit keeps one rhythm in 92 cells of 216. The module counts 95
cells with one organization, because it sets each run against the first
run of its organization: in three cells at a share of one a unit lies
within one percent of that run and 1.1 to 1.3 percent apart between two
others. With either count fewer than half of the cells have one
organization, where the first outcome asked for nine in ten.

By the declared rule the second outcome holds for what the derivation
fixes: a medium holds several organizations, and they share at least
the units that the derivation calls fixed and the reach of the others.
The law does not select. The most frequent organization of a cell holds
five of its six starts or more in 120 cells of 216, where nine in ten
were asked.

**Recorded.**

- *Organizations of a cell.* One in 95 cells, two in 46, three in 33,
  four in 17, five in 15 and six in 10, by the count of the module. The
  most frequent one holds five starts of six in the median.
- *Units.* 3,835 of 4,752 keep one rhythm, and 95 in a hundred of the
  units of a cell in the median. The derivation calls 1,736 fixed. Of
  the 3,016 that it calls free, 871 move and 2,145 keep one rhythm.
- *The lowest rhythm.* No unit emits below 0.95 of its own rate, and
  the lowest stands at 0.955.
- *The rate of a leader.* A fixed unit stands within two percent of the
  rate of its leader in 9,268 of 10,416 units of the runs.
- *Relations.* The mean relation of a pair of the medium lies within
  0.05 of the full conductance across the six starts for 14,600 pairs
  of 16,848.

| Cells | With one organization | Units that keep one rhythm | Units called fixed |
| --- | --- | --- | --- |
| Complete medium of 12 units | 19 of 36 | 347 of 432 | 117 |
| Complete medium of 24 units | 15 of 36 | 615 of 864 | 205 |
| Ring of 12 units | 23 of 36 | 346 of 432 | 214 |
| Ring of 24 units | 19 of 36 | 670 of 864 | 378 |
| Regular medium of 20 units | 10 of 36 | 617 of 720 | 290 |
| Regular medium of 40 units | 9 of 36 | 1,240 of 1,440 | 532 |
| `kappa = 0.1` | 50 of 108 | 2,018 of 2,376 | 1,084 |
| `kappa = 0.3` | 45 of 108 | 1,817 of 2,376 | 652 |
| Share of 1 | 32 of 72 | 1,304 of 1,584 | 723 |
| Share of 0.1 | 28 of 72 | 1,212 of 1,584 | 521 |
| Share of 0.01 | 35 of 72 | 1,319 of 1,584 | 492 |

**Against what was stated before the runs.** Every statement held, and
each was made with two starts of these cells already seen. M1, M2 and
M3 hold with less margin than on those two starts: 99.7, 97.4 and 95.0
in a hundred against 99.8, 98.9 and 96.5. Fewer than half of the cells
have one organization. Four units in five keep one rhythm, 80.7 in a
hundred. The derivation fixes 1,690 of the 3,835 units that keep one
rhythm, so most of what the runs share lies outside what it fixes. No
selection is found. How the relations compare was not known: they are
recorded above.

**Read after the runs.** None of this was declared.

- *Where the start decides, it decides much.* In the 124 cells in which
  some unit moves, the unit that moves the most does so by 19 percent
  in the median: by more than five percent in 98 cells, by two to five
  in 14 and by one to two in 12. A free unit that moves does so by 8
  percent in the median. Over the six starts it takes two rhythms in
  500 cases of 871 and three in 213.
- *A gradient of rates is where the start decides.* With stepped rates
  8 and 9 cells of 36 have one organization, and with drawn rates 17 to
  21 of 36.
- *An organization is told by its parts.* Of the 121 cells with several
  organizations 116 open their stretches in parts that differ between
  starts, and of the 95 with one organization 89 open them in the same
  parts. Every part emits as one through its stretch in 1,241 runs of
  1,296.
- *The relations follow the organization.* Across the six starts the
  mean relation of a pair lies within 0.05 of the full conductance for
  6,934 pairs of 6,966 in the cells with one organization, and for
  7,666 of 9,882 in the others.
- *A fixed unit follows its leader.* Of the 1,736 fixed units 1,035
  lead and 701 follow a leader. A follower has the rhythm of its leader
  within a part in a thousand in 4,118 of its 4,206 runs: in every run
  on the complete media, and on the others from every start for 441
  followers of 457 and from none for 12, all at `kappa = 0.1`.
- *A set slows its leader on a complete medium.* The rhythm of a
  leader lies within two percent of its own rate in 5,696 of its 5,742
  runs on the media of few pairs and in 298 of 468 on the complete
  media: in 62 of 216 at `kappa = 0.3`, where a leader emits at 0.973
  of its rate in the median and at 0.955 at the lowest.
  This is what the recorded count of the rate of a leader misses, and
  what the derivation leaves out when it takes the rhythm of a set for
  the rate of its leader.
- *The misses.* The 91 units of the runs above 1.02 of their reach
  stand in 12 cells, 30 of them on the complete medium of 24 units at
  `kappa = 0.1` and a share of 0.1 and 36 on the regular medium of 40
  units at `kappa = 0.3` and a share of 0.01. The 46 fixed units that
  move stand in 18 cells and move by 1.5 percent in the median and by
  5.0 at most.
- *What the free units that keep one rhythm do.* Of those 2,145 units
  745 emit within two percent of their own rate and 615 within two
  percent of the rate of the fastest unit that reaches them, 72 of them
  both. The 857 others stand between: the median of the 2,145 is 1.04
  times the own rate and 0.95 of the reach. Where a unit stands inside
  its reach is not derived.
- *One cell.* On the ring of 12 units with rates stepped from 1 to 0.7,
  at `kappa = 0.3` and a share of one, the derivation fixes the six
  fastest units, led by the first. Five starts cut the set after its
  ninth unit and one after its eighth. The units above the cut emit at
  0.9999 of the rate of the first in the one case and at 1.0032 in the
  other, and those below it at the rate of the unit that leads them,
  within 0.15 percent. The ninth
  unit has 0.78 of the rate of the first, between the hold edge, 0.758,
  and the capture edge, 0.85, where the fifth statement of Proposition
  48 leaves it to the start. A test holds this cell from two starts.

**What this decides.** For the three steps of the question:

1. *What every organization of a medium shares* is derived in part.
   The two edges give a reach that bounds every rhythm and name units
   that keep one rhythm from every start, and nearly every unit that
   moves is one that they leave free. They fix 37 units in a hundred
   where the runs keep 81.
2. *What the start decides* is where a set is cut behind its leader,
   between the hold edge and the capture edge, and with it which unit
   leads below the cut. Two organizations of a cell are told apart by
   their parts. Every part emits as one through its stretch in 1,241
   runs of 1,296, and in the [tenth step](#floor-rule-difference)
   through a twin moved by `1e-8` in 826 runs of 864. A larger
   perturbation was not run. Nothing in the law selects between them.
3. *The identity of an organization* is not acquired from every start
   under this law with supplied rates. A medium has one organization
   from the six starts in 92 cells of 216. For the others what can be
   stated before a run is the fixed units and the reach of the rest.

The rates are supplied, and a gradient of supplied rates is where the
start decides. Whether the dependence on the start stays when the rates
are a state of the law, as under the
[exchange of capacity](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-capacity-exchange),
was not run with the memory and the write of this chapter.

<a id="floor-rule-memory-engine"></a>
## The memory and its gate in the research law

`run_floor_resonance` executes the three contracts, with three options. With
`stage` the law
keeps for every unit the time of its last emission and the period that it
holds, and it writes the stored phase of a unit that has emitted from that
memory, as a share of a full turn, before the rises of an instant. A unit
that has not emitted keeps the angle of its form. With `gate` a unit takes
the time since its last emission as its period only inside that share of a
turn before the end of its own cycle. With `rhythm` the weight of a pair is
that of its two stored phases times that of the periods that its two units
held before the instant, with the bound of U3 as a share of a turn. Every
emission is the registered Emission (AL) under the live grammar of the
graph, and the weight of two phases is read with the registered phase
affinity, as before. The memory, its gate and the reading of the periods
are rules of the law: no registered operator keeps them, and the registered
Mutation and Self-organization are not executed.

The [tests](../tests/operators/test_floor_stage_engine.py) set the law
against the exact model on eight cases: two pairs with a memory, a pair of
rates 1 and 0.6 and five units of stepping 0.4 with the gate, four unequal
units on a complete medium, and two pairs and five units with the gate and
the reading of the periods. The emissions agree within `1e-7` in
time, the conductances within `5e-6`, and the memory, the refusals and the
breaks of every unit are those of the model. The rule read on angles is
unchanged: its twelve tests against its own model pass as they did.

`remesh_floor_domains` gives the remesh of the
[contract of Recursivity](#floor-rule-recursivity). From a graph of units
and a split of them into parts it returns the graph of the domains, each
with its held sink, its capacity, its form and its members, and the
floors, the medium, the full conductances and the memory with which the
law runs on it. For that the law takes one floor for every unit, one full
conductance for every pair of the medium and a memory at its start. The
graph of the units is not changed. A remesh is refused when a part has no
state in which it rests alone or its units hold different memories. The
remesh is a rule of the law: the registered topological remesh is not
executed, and the registered Recursivity executes only with a declared
depth, as an advisory.

The [tests](../tests/operators/test_floor_domain_remesh.py) set the remesh
against the exact models: the state of rest of a part against the exact
solver, the sums and the levels of a remesh, the remesh by single units,
two remeshes against the remesh by the unions, bands of equal units in
both runs of the law within `1e-9`, and the law on a remesh of unequal
units against the exact shaped law within `1e-7` in time, with its memory.
With the slow marker they run two settled media of seven and of eight
units and the declared case D through both runs of the law, one formation
outside the declared grid and two cells of that grid, one of which fails
its criterion.

With `words` the law names its occurrences as operators and puts them to
the live grammar ([reading](#floor-rule-grammar-words)). The registered
Coherence and Dissonance execute as stages with the pressure refresh, and
the law checks that no form, capacity or relation moved. Mutation and
Self-organization are asked of the grammar owner and recorded, when
admitted, in the history that the engine keeps for the unit.
`remesh_floor_domains` takes a declared `depth`, with which every domain
executes the registered Recursivity. A run returns each decision of the
grammar with the rules that refused it, and the word of every unit.

The [tests](../tests/operators/test_floor_grammar_words.py) first set an
independent reading of U2, U4a and U4b against the grammar owner, on
sixteen histories written by hand. They then set the law against that
reading on the exact model: the same instants, decisions and words through
three breaks of six units, and the same events, relations and memory with
and without the words. With the slow marker they run two settled media
and their domains, whose words begin with Recursivity, Emission and
Coherence, and one cell of the declared grid.

With `gated` the grammar decides ([gate](#floor-rule-grammar-gate)). The
law makes the occurrences of each event in the order of that contract. It
keeps a relation from falling when neither of its units is admitted a
Self-organization, and a unit that is refused a Mutation takes the period
of its emission. A run returns the counts of the relations raised, lowered
and kept, and of the breaks refused.

The [tests](../tests/operators/test_floor_gated_words.py) set the four
statements of Proposition 43 on the gated exact model: equal units at rest
as one, two units at a lag, a reception with and without a handler, a
captured unit and a refused break. They then set the law against that
model: a formation of six units, with its instants, decisions, words,
relations and counts, and the captured pair, which the law holds for as
long as it runs. With the slow marker they run a formation of eight units
and one cell of the declared grid.

With `rest` Coherence is read after each emission
([reading](#floor-rule-coherence-rest)): every unit that emits executes
the registered Coherence right after its Emission, and a unit that takes
a period executes nothing more. The same tests set the statements of
Proposition 44 on the gated model, a unit that holds a handler, a break
at a debt of one and the captured pair that lets go at its second
emission, and then the law against that model: six units under both
readings, read and gated, and the pair. With the slow marker they run one
cell of the declared grid of that reading.

The law takes the pairs of a medium, and no step of it reads a complete
one ([medium](#floor-rule-medium)). The
[tests](../tests/operators/test_floor_sparse_media.py) set it against the
exact model on a ring of five units, with the gate and without it. With
the slow marker they run a declared formation of twelve units on a ring
under the gate and the declared remesh of a settled ring.

What stays in the exact models: the long runs, and with them every count
of the declared grids.
