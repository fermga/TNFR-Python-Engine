# The history of a medium in the floor rule set

This chapter belongs to the [floor rule set](FLOOR_EMISSION_ORGANIZATION.md),
whose [ledger](EMERGENCE_LEDGER.md) tracks its stages. The set is not
canonical, and neither is any rule stated here. Each statement is marked
as proved, as solved or observed on a model at stated parameters, or as
open.

A medium of the set is given whole. Its pairs are supplied, and no write
that reads circles within a fixed reach supplies them
([nearness](FLOOR_NEARNESS.md#floor-rule-nearness-outcome),
[proportions](FLOOR_PROPORTIONS.md#floor-rule-proportions-outcome)). On
2026-12-09 the owner asked that the options most coherent with the
structure and the dynamics of the paradigm be adopted, and of the two
rules that would make a distance grow, a support that a history grows was
taken. This chapter asks which pairs a history writes when a unit is made
inside an organization, and whether the steps between two units then grow
with their number. It finds in the founding document and in the engine
the operator that makes a unit, derives what any history of a stated kind
writes and what the law asks for a unit to be made, and declares a
reading of 144 histories under three rules of the pairs, with its
[outcome](#floor-rule-history-outcome). It answers to obligation E4 of
the [generative chain](EMERGENT_ONTOLOGY.md#generative-chain). The
[tests](../tests/operators/test_floor_history.py) use
[exact models](../tests/operators/_floor_history.py), and no engine code
runs in them. The research law
[executes a birth](#floor-rule-history-engine) through the registered
stages.

<a id="floor-rule-history"></a>
## What a history writes

**The operator that makes a unit.** The founding document gives it to
Expansion: it multiplies derived nodes in phase with the mother node and
generates extensive networks from a coherent nucleus, its example copies
a node and links the copy to it, and its figure is a branching from a
source ([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-history-of-a-medium)).
Emission starts a trajectory, Transition brings a latent form to act and
Self-organization reorganizes the relations of a node from inside: none
of them is given the making of a node. The engine registers the same. A
[derived member](STRUCTURAL_OPERATORS.md#derived-expansion-member) of
Expansion is one unit with the form and a share of the capacity of its
source, born with no pair, and the registered Coupling then relates it to
its source. In the set a unit executes Expansion in the
[exchange of capacity](FLOOR_RATES.md#floor-rule-rates), at an instant at
which one of its pairs emits and it does not. The occasion of a birth is
therefore in the set already, and a history adds one rule to it: at each
Expansion that it executes a unit makes one unit, a copy of itself in
phase with it.

No registered operator gives the new unit a pair of its maker. A birth
supplies no pair, and a Coupling that names its partner relates an
isolated unit, or two units that no chain of relations joins, so the
relations that it creates close no cycle
([Proposition 17](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-assembly)).
The registered Coupling can also propose relations to drawn candidates,
by a count and a seed that are supplied, and the set does not use it.
Two rules that the operators do not have are stated beside the registered
one, to tell what the pairs of a new unit decide.

**Definitions.** A *history* of a medium is a sequence of births. At a
birth a unit, the *maker*, makes a new unit, which has a pair with its
maker. A pair of the new unit with a unit that its maker has a pair with
is *shared* when the maker keeps its own pair with that unit, and *handed
over* when the maker loses it. The *generation* of a unit is zero in the
first medium, and one more than that of its maker. Under the *rule of the
mother* the new unit has no other pair. Under the *copy* it shares every
pair of its maker. Under the *insertion* its maker hands over to it the
pairs with the units that emit at the instant of the birth. The new unit
has the form and the memory of its maker, and its rate after the rise of
that Expansion or before it, which is the *order* of a history. A history
has *ended* when its medium emits as one.

**Proposition 61 (what a history writes).** Write `n` for the units of a
medium, and call *cycles* the count of its independent cycles: its pairs
less its units plus its pieces.

1. *The cycles.* A birth that shares `s` pairs adds `s` cycles, whatever
   it hands over. Under the rule of the mother and under the insertion a
   history writes none: the first adds a tree to each unit of the first
   medium, and the second moves pairs.
2. *The steps of a forest.* Under the rule of the mother two units stand
   apart by the steps between their forebears of the first medium plus
   their two generations, at the most. If no unit has more than `D`
   pairs, with `D` three or more, some unit stands
   `log(n / 3) / log(D - 1)` steps or more from any given one. The steps
   then grow as a logarithm of the units at the least, and they stay
   bounded only where some unit gathers pairs without end.
3. *A copy closes.* Under the copy the farthest steps of a medium never
   pass the larger of two and those of the first medium.
4. *An insertion lengthens.* A birth that hands over one pair and shares
   none puts the new unit on that pair. A history of such births turns
   each of the `P` pairs of a first medium of `m` units into a chain, no
   unit gains a pair, and some two units stand `(n - m) / (2 P)` steps
   apart or more: the steps grow in proportion to the units.
5. *What the law asks.* A unit executes Expansion only at an instant at
   which a pair of it emits and it does not. A medium that emits as one
   makes no unit, and its history has ended for as long as it does. A
   unit made in phase with its maker, with no pair but that one, makes no
   unit while the two emit together. Under the rule of the mother the
   makers are therefore the units of the first medium that hold a pair
   across two instants, and the units that have left the phase of their
   maker.
6. *No place to wind.* A tree has no cycle, so by
   [Proposition 52](FLOOR_WINDINGS.md#floor-rule-windings) the trees that
   a history adds hold no winding, and every winding of the earlier
   readings stands on a cycle that was supplied.

*Proof.* (1) A birth adds one unit and one pair to its maker, one pair
more for each pair that it shares, and no piece. A pair handed over is
moved. (2) Under the rule of the mother no pair is removed, so a unit of
the generation `g` is joined to its forebear of the first medium by `g`
steps. Within `r` steps of a unit there are at most
`1 + D ((D - 1) ** r - 1) / (D - 2)` units, which is `3 (D - 1) ** r` at
the most, so `n` units need `r` of the size stated. A bound `F` on the
steps asks `D` to be `(n / 3) ** (1 / F) + 1` or more. (3) Take the
births of one instant. A new unit has a pair with its maker and with
every unit that its maker had a pair with, so from any older unit but its
maker it stands no farther than its maker does. Take two new units. If
their makers have a pair, each new unit has a pair with the maker of the
other, and they stand two steps apart. Otherwise a shortest way between
the two makers has a unit beside each of them, with which the two new
units have a pair, so they stand no farther apart than their makers. No
pair is removed, so no two older units move apart. (4) The new unit
stands between its maker and the unit of the pair handed over, each of
which keeps its count of pairs, and it has two. The `n - m` new units lie
on `P` chains, so one chain holds `(n - m) / P` of them or more, and the
unit in its middle stands half of that from both its ends, which every
way out of the chain passes. (5) By the fourth statement of
[Proposition 49](FLOOR_RATES.md#floor-rule-rates) an instant exchanges
nothing exactly when every unit that has a pair with an emitter emits at
it, and the exchange stops for good only where the medium emits as one.
A unit that emits at every instant at which its one pair does executes no
Expansion. (6) A winding is a whole number of turns around a cycle of the
medium.

**What the proposition leaves open.** How the generations of a forest
grow under the law, and when a history ends: both are read. Whether the
law holds a relation on a pair that a history writes. A birth that hands
over some pairs and shares others: the order in which the pairs of a unit
emit in its cycle is a circle, and a rule that cut it in two could share
the pairs at its two cuts, which is how a surface is refined. Nothing of
it is derived here.

**What stays supplied.** The first medium, which has to hold two units
that emit apart: one unit, or a medium that emits as one, makes nothing.
The order of a history, as in the registered derived member, and the
ratio one of the copy. The rise, by which a new unit differs from its
maker. Under the copy and under the insertion, a rule that no registered
operator has.

**Solved on cases.** The [tests](../tests/operators/test_floor_history.py)
hold each.

- *The counts, on graphs with no law.* Over 34 drawn births on a ring of
  six units, a birth adds as many cycles as the pairs that it shares.
  Under the rule of the mother 200 units made by one unit stand two steps
  apart at the most, made each by the newest they stand 199 apart, and
  made by drawn units their deepest generation stays under four times the
  logarithm of their number. Copies drawn two at an instant, on a pair, a
  ring and a path, never pass the first steps. Insertions drawn on a
  ring, a pair and a complete medium of four keep the cycles and the
  pairs of each unit, and reach the steps of the fourth statement.
- *Two units that emit as one,* at a full conductance of 0.1 written at a
  share of one. No unit is made.
- *Two units half a turn apart,* under the rule of the mother. The two
  make a unit each in turn, six each in 5.6 turns, and the 14 units then
  emit as one: two stars of seven, three steps across, with a relation on
  each of the 13 pairs. With the rate taken before the rise they make
  nine each. No unit is made afterwards.
- *The same two units under the insertion.* The 14 units are a chain, 13
  steps across, and each unit has two pairs at the most.
- *The same two under the copy.* At 16, 32 and 64 units the farthest
  steps are two, and at 64 units the medium has 1,383 cycles.
- *At a share of a tenth,* under the rule of the mother, a new unit
  leaves the phase of its maker and makes. At 64 units the makers are of
  four generations, 22, 24, 14 and 2 births from the first to the fourth,
  the deepest generation is 2, 3 and 4 at 16, 32 and 64 units, and the
  medium is a tree.
- *A ring of 12 units under the insertion.* It is a ring of 16, 32 and 64
  units, 8, 16 and 32 steps across.
- *A torus of 12 units.* Under the rule of the mother it keeps its 13
  cycles, and under the insertion it stands 4, 7 and 11 steps across at
  16, 32 and 64 units, with four pairs a unit.

<a id="floor-rule-history-seen"></a>
## Seen before the declared reading

Pilots of 2026-12-09, from starts that no declared table uses: two units
with the second at 0.45, 0.5 and 0.55 of its fall, and a ring and a torus
of 12 units from the seeds 0 and 1.

- *A first form of the birth.* A unit first made one unit for each of its
  pairs that emitted at an instant. The research law executes one
  Expansion for a unit at an instant, whatever the number of those pairs,
  so the rule is one unit for each Expansion.
- *Held and not held.* At a share of one a new unit takes a full relation
  with its maker at their first common emission and emits with it. At a
  share of a tenth that relation is a tenth of the full one, the new unit
  leaves the phase of its maker, and both then make at the emissions of
  the other.
- *How a history ends.* Three instants at which every unit emits were
  first taken as the end. One pilot history of 16 broke apart after them
  and made 76 units more, so twelve are asked, and an ended history is
  followed over 40 instants more.
- *The generations at 512 units,* under the rule of the mother at a share
  of a tenth with the rate taken before the rise: 2, 20, 34, 47, 56, 65,
  68, 63, 51, 39, 27, 18, 12, 7, 3 and 1 units from the first medium to
  the fifteenth generation, 6.1 in the mean, where the natural logarithm
  of 512 is 6.2. The mean generation rose by 0.5 to 1.0 at each doubling
  of the units from 16.
- *Threads.* With eleven workers and the threads of the linear algebra
  left free a history of 128 units took 20 to 40 seconds, and one second
  with one thread a worker.

**A rehearsal of the whole table.** The module of the table below ran its
144 histories from the pilot starts, in 4 minutes 43 seconds with eleven
workers of one thread each. No cycle is written in 96 histories of 96.
The 16 histories that end stay ended, at 12 to 164 units. The steps of a
forest hold at 284 shapes of 284, no history of the mother passes four
times the logarithm, and the insertion and the copy hold their steps in
48 histories of 48 each. Under the rule of the mother at a share of one,
11 histories of 24 end, and the deepest generation is one in 11, two in
eight, three in four and four in one. At a share of a tenth all 24 reach
512 units, with a deepest generation of 3 to 15 and 9 to 29 steps across.
Under the insertion a ring stands half its units across and two units
all of them less one. Under the copy the steps are two, three or six.

<a id="floor-rule-history-reading"></a>
## The reading, declared before any run

**The table.** 144 histories: the three rules, a full conductance of 0.1
and of 0.3, a share of the write of one and of a tenth, the two orders,
and six first media of equal units. Two are a pair of units with no
relation, the first having just emitted and the second 0.4 and 0.6 of its
fall on. Two are a ring of 12 units and two a torus of three by four,
from the forms of the seeds 2 and 3. A unit makes one unit at each
Expansion that it executes.

**What is read.** A history is followed until it holds 512 units, 128
under the copy, until it has ended, or over 60 turns of a unit alone. It
has *ended* when every unit emits at twelve instants in a row, and it is
then followed over 40 instants more. At 16, 32, 64, 128, 256 and 512
units and at its end: the units, the pairs and the cycles of the medium,
its farthest steps, the most pairs of a unit, the deepest generation and
the mean one, and the pairs of a maker and its unit that hold a relation.
For a history: the births by the generation of their maker and the time
of the last one.

| Regularity | Criterion |
| --- | --- |
| H1. No cycle is written | Under the rule of the mother and under the insertion, the cycles of the medium are those of its first medium at every count read, in every history. |
| H2. An ended history stays ended | No history that has ended makes a unit, or emits at two instants, over the 40 instants that follow. |
| H3. The steps of a forest | Under the rule of the mother the farthest steps are at most those of the first medium plus twice the deepest generation, at every count read. |
| H4. No chain under the rule of the mother | Under the rule of the mother the deepest generation is at most four times the natural logarithm of the units, at every count read, in every history. |
| H5. Inserted: in proportion | Under the insertion some two units stand `(n - m) / (2 P)` steps apart or more and no unit has more pairs than a unit of the first medium, or than two, at every count read, in every history that makes a unit. |
| H6. Copied: within the first steps | Under the copy the farthest steps are at most the larger of two and those of the first medium, at every count read, in every history. |

Recorded with no criterion: by rule, share and order, how the histories
stop and their units, farthest steps, deepest generation and most pairs
of a unit at the end; the histories that make no unit; the units of those
that end; the pairs of a maker and its unit that hold a relation; under
the rule of the mother, the deepest generation at 32, 128 and 512 units
and the mean one from 32 units on, and the deepest generation at a share
of one.

**How the reading is decided.** For the rule that the operators give,
the rule of the mother. The first outcome of the
[program](RESEARCH_PROGRAM.md#research-current-question) holds for a
history that ends or keeps its units within one generation: its steps
stay bounded. The second holds for a history whose generations deepen
while H4 holds: its steps grow as a logarithm at the most on the units
read. The third holds for a history that fails H4, which is reported as
found. H1 and H3 check the first two statements of the proposition on
those histories. For the two rules that the operators do not have: the
first outcome holds under the copy if H6 does, and the third under the
insertion if H5 does, a medium of one dimension for which the rule had to
hand a pair over. H2 checks that a medium that emits as one stays so.

**Stated before the runs.**

- The six are expected to hold in every history: H1, H3, H5 and H6
  follow from statements that are proved, so they are read as checks of
  the reading, and the rehearsal holds H2 and H4 in all.
- Under the rule of the mother about half of the histories at a share of
  one are expected to end, at a dozen to two hundred units, with a
  deepest generation of one to four. At a share of a tenth none is
  expected to end, and the deepest generation at 512 units is expected
  between 3 and 15.
- The mean generation at 512 units is expected under seven.
- Under the insertion a ring is expected to stand half its units across
  and two units all of them less one.
- So the first and the second outcome are expected under the rule of the
  mother, in different cells, and the third under the insertion alone.
- Not known: whether a ring or a torus of the declared seeds makes any
  unit at a full conductance of 0.3; the units at which a history ends;
  whether any ended history breaks apart.

**The duration.** Measured before launching, on the rehearsal: 4 minutes
43 seconds for the 144 histories with eleven workers of one thread each.
The table is estimated at four to seven minutes.

<a id="floor-rule-history-outcome"></a>
## The outcome of the reading

The 144 histories were read once, on 2026-12-09, in 4 minutes 49 seconds
with eleven workers of one thread each, where four to seven minutes were
stated. None broke. One sentence of this chapter was corrected after the
launch and before any history was read, with a second dated copy: it
said that a Coupling that names its partner relates a unit of another
piece of the medium, where the registered scope is two units that no
chain of relations joins. The table, the criteria and what was stated
before the runs are as declared.

| Regularity | Outcome |
| --- | --- |
| H1. No cycle is written | 96 histories of 96. Holds. |
| H2. An ended history stays ended | 17 histories of 17. Holds. |
| H3. The steps of a forest | 284 counts read of 284, in 48 histories. Holds. |
| H4. No chain under the rule of the mother | 48 histories of 48. Holds. |
| H5. Inserted: in proportion | 48 histories of 48. Holds. |
| H6. Copied: within the first steps | 48 histories of 48. Holds. |

**Under the rule that the operators give, the first outcome and the
second.** By the rule declared, 11 histories of the 48 of the mother
give the first outcome, 37 the second and none the third. The 11 are
those that end, all at a share of one: the eight that start from two
units, and three of the four that start from a ring at a full
conductance of 0.3. The 37 hold 512 units or more with a deepest
generation of two or more, within four times the logarithm of their
units: the 24 at a share of a tenth and 13 at a share of one. Under the
copy the first outcome holds. Under the insertion the third does, a
medium of one dimension, by a rule that hands a pair over and that no
operator has.

**Recorded.** These counts were written by a script made before the runs
were read.

- *How the histories stop.* 17 end, 11 under the rule of the mother and
  six under the insertion, and the other 127 reach their units. None
  runs out its 60 turns and none makes no unit: every ring and every
  torus of the declared seeds makes units at both conductances.
- *The histories that end.* Under the rule of the mother they hold 10,
  12, 12, 14, 16, 16, 18 and 22 units from two units and 78, 96 and 128
  from a ring. Under the insertion they hold 10, 12, 14 and 16 from two
  units and 84 and 140 from a ring. The last birth comes 3.7 to 15.3
  turns of a unit alone after the start. In each of the 17 every pair of
  a maker and its unit holds a relation, 612 pairs in all, and over the
  40 instants that follow no unit is made and every unit emits at every
  instant.
- *Under the rule of the mother at a share of one.* 11 histories of 24
  end. The deepest generation at the end is one in ten histories, two in
  eight and three in six. The 13 that do not end stand 7 to 11 steps
  across at 512 units or more, with 36 to 104 pairs on one unit.
- *Under the rule of the mother at a share of a tenth.* All 24 reach 512
  units. With the rate taken after the rise the deepest generation is 3
  to 6, the medium stands 9 to 13 steps across and one unit holds 24 to
  82 pairs. With the rate taken before it they are 7 to 15, 16 to 29 and
  14 to 41.
- *The generations.* Over the 37 histories of the mother that reach
  their units the deepest generation is 7, 13 and 15 at the most at 32,
  128 and 512 units. The mean generation at 512 units is 6.16 at the
  most, where the natural logarithm of 512 is 6.24, and it rises by 0.03
  to 1.03 from 256 units to 512, by 0.18 in the median. Those histories
  take 1.6 to 24.8 turns to hold 512 units, 3.2 in the median.
- *Under the insertion.* The farthest steps over the units at the end
  are 0.9 to 0.998 from two units, 0.5 from a ring and 0.138 to 0.273
  from a torus. One unit holds two pairs at the most from two units and
  from a ring, and four from a torus.
- *Under the copy.* At the end the media stand two steps across from two
  units, three from a torus and six from a ring. They hold 1,627 to
  9,507 cycles, and one unit up to 233 pairs.
- *The relations on the pairs written.* Where a history stops, a pair of
  a maker and its unit holds a relation in 11,908 cases of 19,538 under
  the rule of the mother: 4,467 of 7,125 at a share of one and 7,441 of
  12,413 at a share of a tenth. Under the insertion they are 6,024 of
  7,648 and 2,403 of 7,318, and under the copy 1,223 of 3,553 and 912 of
  3,297.

**Read after the outcome.** None of this was declared. A second script
read the kept histories again and ran none.

- *A step at a doubling.* Under the rule of the mother at a share of a
  tenth, with the rate taken after the rise, the media stand 5, 6, 7.5,
  8, 9.5 and 11 steps across in the median at 16, 32, 64, 128, 256 and
  512 units: one step more at each doubling in the median, and none to
  two in every history. With the rate taken before the rise they stand
  7.5, 9.5, 11, 14.5, 17.5 and 19.5 steps across, 1.5 to 4 more at a
  doubling in the median and eight at the most.
- *At a share of one the steps stop.* The histories of the mother that
  hold 32 units or more stand 7 to 8 steps across in the median at every
  count read from there to 512. At each of the last three doublings they
  gain none in the median and one at the most. In 12 of the 13 that do
  not end, the units of the first medium and the units that those made
  make every birth but two at the most, about half each. The most pairs
  of a unit grow from 6 at 32 units to about 50 at 512, in the median.
- *The pace.* At a share of a tenth the units double in 0.3 to 0.7 turns
  of a unit alone in the median, at each of the five doublings, and from
  32 units on the time of a doubling does not lengthen. At a share of
  one they double in 0.5 to 1.5 turns in the median.
- *Against makers drawn evenly.* If the maker of each unit were drawn
  evenly among the units that there are, the `k`-th unit of a history
  that starts from `m` would stand in the generation `H(k - 1) - H(m - 1)`
  in the mean, with `H` the harmonic sum: a logarithm of the units. At a
  share of a tenth with the rate taken before the rise, the mean
  generation of a history over that mean is 1.17, 1.03, 1.04 and 0.94 in
  the median at 64, 128, 256 and 512 units, and 0.73 to 1.28 at the end.
  With the rate taken after the rise it is 1.02, 0.80, 0.65 and 0.57,
  and at a share of one it falls to a half: the older units make more.
  In no cell is it larger at 512 units than at 64 in the median.
- *A logarithm or a small power.* Under the rule of the mother at a
  share of a tenth a straight line through the logarithms of the steps
  and of the units has a slope of 0.14 to 0.26 with the rate taken after
  the rise and of 0.26 to 0.43 before it. A logarithm alone gives 0.23
  over those counts, and one less a constant gives more, so six counts
  from 16 units to 512 do not tell a logarithm from a small power.
- *The two other rules at each count.* Under the insertion the steps
  double with the units: 8, 16, 32, 64, 128 and 256 in the median of
  three cells of four. Under the copy they are two to six, three in the
  median, at every count from 16 units to 128.
- *The bound of H3 is reached.* At some count read the farthest steps
  are those of the first medium plus twice the deepest generation.
- *Solved again.* The [tests](../tests/operators/test_floor_history.py)
  solve five declared histories again from what the reading stored, and
  one of 513 units and fifteen generations under the slow marker.

**Under the adopted write.** A pilot, made after the outcome was read and
with no criterion of its own. The declared histories ran under the write
as it stands. The set has since 2026-12-09 the write read on the circle
of the pair
([adopted](FLOOR_PROPORTIONS.md#floor-rule-proportions-adopted)), which
is the same write while the periods of every pair stay within a ratio of
1.5. The 144 histories were run again under it, in 4 minutes 41 seconds,
and read by the same module. The six regularities hold in the same
counts. The same 17 histories end, at the same units, and each history
of the mother gives the outcome that it gave. To the last birth 96
histories of 144 are one history under both writes. The other 48 differ
in some count at the stop or in the instant of the last birth, and none
in how it stops.

**Against what was stated before the runs.**

- The six regularities were expected to hold in every history, and they
  do.
- About half of the histories of the mother at a share of one were
  expected to end, at a dozen to two hundred units, with a deepest
  generation of one to four. 11 of 24 end, at 10 to 128 units, and the
  deepest generation at a share of one is one to three.
- At a share of a tenth none was expected to end, with a deepest
  generation of 3 to 15 at 512 units. None ends, and it is 3 to 15.
- The mean generation at 512 units was expected under seven. It is 6.16
  at the most.
- Under the insertion a ring was expected to stand half its units across
  and two units all of them less one. They do, in 16 histories of 16
  each.
- The first and the second outcome were expected under the rule of the
  mother, in different cells, and the third under the insertion alone.
  The third holds under the insertion alone. Under the rule of the
  mother the second holds in every cell, and the first beside it at a
  share of one only.
- What was not known. Every ring and every torus of the declared seeds
  makes units at a full conductance of 0.3. The histories that end hold
  10 to 140 units. No ended history breaks apart over the 40 instants
  that follow.

**What this decides.** A history under the rule that the operators give
writes trees on its first medium. They hold no cycle, and on the counts
read their steps stay within a logarithm of their units.

The registered operators give a new unit one pair, with its maker. No
cycle is then written, so what a history adds can hold neither a winding
nor a face, and every cycle of a medium is one that was supplied. The
steps are bounded by those of the first medium plus twice the deepest
generation, and that generation stays within four times the logarithm of
the units in every history read. Where a new unit leaves the phase of
its maker a medium gains one to four steps at each doubling of its
units in the median, by the order of the history, while it doubles in
about half a turn, and its generations deepen no faster than those of
units whose makers are drawn evenly. By the rule declared that is the
second outcome. The counts do not exclude a small power beyond them.

Where the write holds a new unit in the phase of its maker, a history
can end by itself. The medium comes to emit as one, no unit executes an
Expansion any more, and it stays so. Under the rule of the mother every
history from two units ends that way at a share of one: two units that
emit apart make ten to twenty-two units that emit as one, with a
relation on each pair that was written, and then nothing more. The histories of that share that do
not end keep making units around the first ones, and their steps stop
growing from 64 units on.

A copy closes a medium on itself, and an insertion lengthens it in
proportion to its units, which is one dimension. Neither is the rule of
an operator. Of the three rules none is proved or read to write a medium
with cycles whose steps grow as a root of its units, as those of a
medium of two dimensions or of three do. That would take a birth that
shares some of the pairs of its maker and hands others over, which the
proposition leaves open.

What stays supplied. The pairs of every medium with a cycle. The first
medium of a history, which has to hold two units that emit apart. That
every Expansion of the exchange makes a unit: the registered Expansion
has a plain stage and a derived member, and nothing in the engine or in
the founding document says when a unit executes the one or the other.
The order of a history and the ratio one of the copy. The rise. And
under the copy and under the insertion, the rule itself.

What the outcome hands on. To nearness (E4): the rule that the operators
give writes no cycle, so the rings and the torus of the readings stay
supplied, and a rule that wrote such a medium would have to share some
pairs and hand over others. To the bound (E5): on what a history writes
two units stand a few steps apart on the counts read, so a rate in steps
would bound little there. To objects (E6): what a history adds holds no
winding, and a history that ends leaves an organization that formed from
two units and stopped by itself. To the supplied numbers (E10): the
making of a unit would add the order, the ratio one and the occurrence
of the derived member to the list.

Limits. One table of 144 histories: three rules, two orders, first media
of two and of 12 units, two conductances, two shares and two starts
each. The counts are read to
512 units, and to 128 under the copy, and they do not tell a logarithm
from a small power. A history that reaches its units is stopped while it
still makes units, and whether it would end later is not read. A unit is
made at every Expansion, one for an Expansion whatever the pairs that
emitted, as a copy of its maker. The insertion read hands over the pairs
with the emitters of the instant, and no other division of the pairs was
run. The histories are those of the exact model. The declared ones ran
under the write as it stands, and the adopted write is read on them in a
pilot only.

<a id="floor-rule-history-not-adopted"></a>
**Not adopted, on 2026-12-09.** Under the owner's delegation of that day
the making of a unit stays an option of the research law and does not
enter the set, for three reasons that this chapter gives. What the rule
of the operators writes holds no cycle, so it supplies none of the media
with a cycle that the readings of the line consume. With the rule in the
set a medium would rest only where it emits as one, since every instant
at which a pair emits and its other unit does not would make a unit: the
settled media of several parts of the earlier readings would be passages
of a history and not states. And the occurrence of a birth at every
Expansion is itself supplied. The cost is that the support of the set
stays a premise. A later question can take the option from the research
law, with a rule for the pairs.

<a id="floor-rule-history-engine"></a>
## Executed in the research law

The [law of resonant relations](../src/tnfr/research/floor_resonance.py)
takes the making of a unit as an option of its exchange of capacity,
`births`, and a [law of histories](../src/tnfr/research/floor_history.py)
continues it on the medium as it grows. Neither is canonical. With the
option a unit that rises in an exchange executes the registered
[derived member](STRUCTURAL_OPERATORS.md#derived-expansion-member) of
Expansion in the place of the plain stage: it rises as before, and one
unit is born with its form, its stored phase and no relation. The maker
then executes the registered Coherence, as in every exchange, and the
registered Coupling, which names the new unit as its partner and admits
the pair. Every stage runs under the live grammar of the graph. The
history of glyphs of a maker reads Expansion, Coherence and Coupling for
each instant at which it rose, and that of an emitter Emission, with
Silence where one of its pairs did not emit.

What the law supplies beyond those stages. That every Expansion of the
exchange is the derived member. The identity of the new unit. The ratio
one of its form, and a ratio of capacity that gives it the rate of its
maker, after the rise or before it, on a unit with one sink and no
relation. The sink of the new unit, as that of its maker. The pair that
the birth adds to the medium, and the memory of the maker, which the new
unit takes: the time of its last emission and its period. A maker that
holds the period that it has alone hands on a memory of that kind, so
the new unit holds its own period at the rate that it took, as in the
exact model. The registered Coupling relates the two units by an edge. A
pair of the medium holds a conductance only once a write gives it one,
so the law withdraws that edge: the Coupling stage is executed for its
admission, and the law writes the relation of the pair at the first
common emission of the two.

The [tests](../tests/operators/test_floor_history_engine.py) run two
units half a turn apart against the exact model, at a full conductance
of 0.1 written at a share of one. Over 1.2 turns the law makes two
units, and over 3.0 turns six, in a test with the slow marker. The
births come at the instants of the model within `1e-6` of a turn, by the
same makers in turn, with the same emissions, rates within `1e-9` of
those of the model and a medium that is a tree. A pair of a maker and
its unit holds the full conductance from their first common emission,
and the first two units hold no relation. Two units that emit as one
make nothing and execute no Expansion. A run stops at the units that it
is asked, and the option is refused without the exchange or with an
order that is not declared. With the rate taken before the rise,
[other tests](../tests/operators/test_floor_law_edges.py) hold the same
two units to the exact model over 1.2 and 3.0 turns, in their births,
emissions, rates and relations, and the period of a new unit to the one
that it has alone under both orders. On a ring of four units, where two
units are made at one exchange, the law has the births, the emissions,
the rates and the relations of the exact model over one turn under
both orders, in tests with the slow marker.

Limits. Histories of two to eight units, over three turns at the most,
with a step of 0.02 of a turn for the flow. The law returns at each
exchange that makes a unit and is run again on the new medium, so the
histories of the reading are those of the exact model.
