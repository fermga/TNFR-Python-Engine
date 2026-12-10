# The parts of a medium as units in the floor rule set

This chapter belongs to the [floor rule set](FLOOR_EMISSION_ORGANIZATION.md),
whose [ledger](EMERGENCE_LEDGER.md) tracks its stages. The set is not
canonical, and neither is any rule stated here. Each statement is marked
as proved, as solved or observed on a model at stated parameters, or as
open.

A settled medium is cut into parts, sets of units that emit as one. The
[remesh](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-recursivity) of the set
takes such a part as one unit, with a sink, a rate, a form and a level of
its own, and it was stated before the rates became a state of the law.
With the [exchange of capacity](FLOOR_RATES.md#floor-rule-rates) nothing
said what a part takes at an emission of another one. This chapter asks
whether a medium of parts is a medium of the same law, with which
numbers, and what the same step gives when it is taken again. It reads
what the founding document gives Recursivity, derives the steps of a part
and the cuts on which the parts are units of the law, and declares a
reading of 240 runs with its [outcome](#floor-rule-parts-outcome). It
answers to obligation E8 of the
[generative chain](EMERGENT_ONTOLOGY.md#generative-chain). The
[tests](../tests/operators/test_floor_part_units.py) use
[exact models](../tests/operators/_floor_part_units.py), and no engine
code runs in them. The research law
[executes the steps of a part](#floor-rule-parts-engine) on a remeshed
medium.

<a id="floor-rule-parts"></a>
## The law of the parts

**The operator of a scale.** The founding document gives the passage
from one scale to another to Recursivity: the capacity of a structure to
act at other scales without losing its operative pattern, written
`S(x) = S(kx)` with a scale `k`, and it holds that nodes nest in nodes
under one formalism
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-parts-of-a-medium)). It
states no law for the numbers of a structure at the next scale. In the
engine the registered Recursivity stage is an advisory that moves
nothing, and the research law of the set
[remeshes](../src/tnfr/research/floor_domains.py) a medium into the
medium of its domains: a domain takes the sum of the sinks of its units,
the rate at which their inverse rates add, the sum of their relations
and of their full conductances with another domain, and the level at
which a unit of that rate has, alone, the period of the rest of the
domain alone
([Proposition 41](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-recursivity)).
That remesh carries no exchange. The question is what the exchange gives
a domain, and whether the result is the law again.

**Definitions.** A *cut* of a medium splits its units into *parts*, and
the cut of a settled medium is the one into the sets that emit as one.
For a unit `u` and a part `B` that does not hold it, `p_uB` is the number
of pairs of `u` with units of `B`. A cut is *even* when `p_uB` is one
number `p_AB` for all the units `u` of each part `A`. With `n_A` the
units of `A` and `P_AB` the pairs between two parts,
`n_A p_AB = n_B p_BA = P_AB`. The units of a part are *alike* when they
have one rate, one form and one memory, and the pairs between two parts
one relation. A part *rests alone* when its units, with no other unit
and with the full relation on each of their pairs, have a state that
repeats, in which the units at their level open every other one. Its
*own level* is the level at which one unit with the sum of its sinks,
and the rate at which its inverse rates add, has alone the period of
that rest. The *medium of the parts* has one unit for each part, with
those numbers and that level, and between two parts a pair of the count
`P_AB`: its full conductance is `P_AB` times that of a pair, its
relation the sum of the relations, and at an emission of `B` that `A`
does not share `A` rises `p_AB` steps and `B` lowers `p_BA`.

**Proposition 62 (the law of the parts).** Write `g` for the rise and
`N_A(t)` for the count of the emissions of a part.

1. *The steps of a unit of a part.* While the parts of a cut emit as
   one, a unit `u` of `A` rises `p_uB` steps at each emission of `B`
   that `A` does not share, and lowers as many at each emission of `A`
   that `B` does not share. Its rate is its first rate times `g` to
   `sum_B p_uB (N_B - N_A)`. A unit with no pair outside its part keeps
   its rate.
2. *An even cut: a part takes its steps as one.* In an even cut the
   rates of the units of a part keep their ratios, the rate of the part
   takes `p_AB` steps at an emission of `B`, and the product of the
   rates of the parts, each to the power of its size, is kept.
3. *Alike units: the same law.* In an even cut whose units are alike at
   one instant, they are alike at every later one, and the parts follow
   the law of the units on the medium of the parts, with the level of a
   unit. This holds for every state, with relations between the parts,
   and through every push that moves the units of a part alike.
4. *Unlike units: a level of its own.* Take an even cut whose parts hold
   no relation with each other and are written none, each of which
   rests alone, and in which every unit takes the period. Once the
   inside of each part is at its rest, the instants of the medium are
   those of the medium of the parts, in which each part has its own
   level and stands at the stage of its rest. This holds for every lag
   of the parts, and through a push that multiplies the rates of the
   units of a part by one number.
5. *The step taken again.* A unit with a size, a level of its own and
   pairs with a count is a unit of one family of laws, and the unit of
   the set is its member of size one. An even cut of a medium of that
   family, in which every member of a set takes the same steps at an
   emission of each other set, gives a medium of the family: sizes add,
   counts add and inverse rates add. To cut the units into parts and
   the parts into sets is to cut the units into the sets. On a medium in
   which every pair can relate every cut is even, at every level, with
   `p_AB = n_B`.
6. *What the step does to the numbers.* The steps of a part at an
   emission of another are the pairs between the two over its own size,
   and its steps at an emission of all the others are the pairs that
   each of its units has outside it. They are fewer than the pairs of a
   unit for a unit that has a pair inside its part, and for parts of a
   width `L` on a medium whose pairs join near units they fall as
   `1 / L`. On a medium in which every pair can relate they grow with
   the parts, as the size of the other one. They are those of a unit
   only where no pair of a part lies inside it.
7. *A cut that is not even.* If two units of a part have different
   numbers of pairs with another part, the ratio of their rates moves by
   a whole power of `g` at every emission of either part. The inside of
   the part then has no one shape, the rest that it would have alone
   moves with the counts of its neighbours, and neither the third
   statement nor the fourth gives it a unit. A part that holds one unit
   with no pair outside it and one with such a pair is of that kind, as
   every arc of three units or more of a ring is.
8. *A part pushed as one.* Under the third statement or the fourth, the
   answer of a medium to a push on a part is the answer of the medium of
   the parts to a push on its unit. When a part emits once less than
   each of the parts that it has pairs with, its rate rises by the pairs
   that each of its units has outside it, and that of each of those
   parts falls by `p_BA`.

*Proof.* (1) The exchange moves one step at each pair with one emitter,
and the units of a part emit together, so only its pairs with other
parts move it. With the counts shared in a part, the second statement
of [Proposition 49](FLOOR_RATES.md#floor-rule-rates) gives the rate.
(2) Every unit of `A` takes `p_AB` steps, so every inverse rate of `A`
is divided by one number, and so is their sum. At an emission of `B`
alone the logarithm of the rate of `A` rises by `p_AB ln g` and that of
`B` falls by `p_BA ln g`, and `n_A p_AB = n_B p_BA`. (3) Follow the
rules of the law one by one. In the flow a unit of `A` reads its own
form, its sink and the sum of the relations of its pairs times the forms
across them: with alike units that sum is `p_AB` times one relation
times the form of `B`, the same for every unit of `A`, and the pairs
inside `A` carry nothing between equal forms. The units of a part reach
their level together and rise by one boost. The write gives the pairs
between two parts one value, since it reads the stages and the periods
of their units, which are shared, and moves one relation. The memory
and the gate read one last emission and one period alone. The exchange
moves every unit of `A` by `p_AB` steps. So the units stay alike, and
the row of a unit of `A` is the row of the part in the medium of the
parts, divided by `n_A`: its sink is `n_A` sinks, its relation with `B`
is `P_AB` relations, and it stands at its level when a unit of `A`
does. This is the quotient of a network by a balanced colouring, whose
arrows are counted
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-parts-of-a-medium)),
carried through the events of the law. (4) With no relation
across the cut, the heights `h` of the units of a part above the sink
follow `dh / dt = -R(t) K h` between two of its emissions, with `K` the
sinks plus the Laplacian of its full relations and `R(t)` its rates. By
the second statement `R(t)` is one matrix times one number that moves at
the emissions of the other parts, so in the time `tau` that advances by
that number the inside of the part follows one flow that reads nothing
outside it, and it emits as it would alone. At its rest it emits each
time `tau` has grown by the period of that rest. A unit with no relation
emits when its own time has grown by its fall to its level, by the first
statement of [Proposition 60](FLOOR_INFLUENCE.md#floor-rule-influence),
and the own level makes the two amounts one. A push that multiplies the
rates of the part by one number moves that number only. (5) The proofs
of the third and of the fourth statement read of a unit its sink, its
level, the relations of its pairs and its steps, and these are what a
unit of the family has. A unit of `A` has `sum over B in a set` of
`p_AB` pairs with that set, which is the count of the pairs of the
medium between the two sets over the size of the set of `A`. Where
every pair can relate, a unit has a pair with every unit of another
part. (6) `sum_B p_AB` counts the pairs of one unit of `A` that leave
`A`. A part of width `L` in `d` dimensions holds of the order of `L ** d`
units and `L ** (d - 1)` pairs with a neighbour. (7) By the first
statement the ratio of the rates of `u` and `v` is their first ratio
times `g` to `sum_B (p_uB - p_vB) (N_B - N_A)`, and `N_B - N_A` moves by
one at each emission of `B` or of `A`. The proofs of the third and of
the fourth statement use one number for the steps of the units of a
part. A unit of an arc with no pair outside it has `p = 0`, and an end
unit has one. (8) A push that moves the units of a part alike, or by one
number, is a move of the rate of its unit, and the two media stay equal.
The count is the fourth statement of
[Proposition 56](FLOOR_CURRENTS.md#floor-rule-pushes) on counted pairs.

**What the proposition leaves open.** Whether the inside of a part comes
to its rest from every start: the fourth statement takes it there. An
even cut with unlike units whose parts hold a relation: the flow then
reads the forms inside the other part, which differ, and the reading
measures what a part with its own level misses. A cut that is not even:
nothing here says what holds such a part together, nor by what law it
emits, and the reading sets the parts of such cuts against their media.

**What stays supplied.** The medium, and with it whether a cut can be
even. The cut, which the start decides. The rise. The gate, which reads
a duration of the parameter and not an own time: the fourth statement
asks that every unit take the period.

**Solved on cases.** The [tests](../tests/operators/test_floor_part_units.py)
hold each.

- *The counts of a cut.* A ring of 12 units cut into arcs of 3, 4 and 5
  has one pair between every two arcs, its units inside an arc have no
  pair outside it, and the cut is not even. The same cut of a medium in
  which every pair can relate is even, and the part of three takes four
  and five steps. On a torus of six by six the columns are an even cut
  with one step to each neighbour, and so are the columns taken three
  apart. Two columns side by side are not.
- *The rest of a set alone.* For four units of rates 1, 0.95, 0.9 and
  0.97 with a relation of 0.1 on every pair, the period and the heights
  are those of the earlier exact model. Their own level is 0.3128,
  where that of a unit is 0.2910, and alike units have that of a unit.
  Two units of rates 1 and 0.5 with a relation of 0.01 do not rest as
  one.
- *Units of size one.* The medium of the parts of a cut into single
  units is the law of the units: seven units on a ring with two chords
  emit at the same instants over 300 of them.
- *Alike units.* A complete medium of 12 units is cut into parts of 3,
  4 and 5 alike units, with drawn rates and forms for the parts, at a
  share of one and of a tenth. Over 300 instants the parts emit at the
  instants of their units, within `1e-10` of the parameter, through
  relations between parts that reach the full one and through instants
  at which two parts emit as one. The product of the rates of the
  parts, each to the power of its size, is kept.
- *The step taken again.* Six parts of two alike units are taken in
  three sets of two parts. The sets have the size 4 and pairs of the
  count 16, the numbers of the cut of the units into the sets, and the
  units, the parts and the sets emit at the same instants over 200.
- *Unlike units.* Eight units whose rates step down by 0.3 in all, at a
  full conductance of 0.1 written at a share of a tenth, settle in two
  parts of four that hold no relation, with a period of 1.0902 and a
  lag of 0.6936. Each part takes four steps at an emission of the
  other. With its own level a part emits at the instants of its units,
  and with the level of a unit it misses the period by 0.077 of it.
- *A push.* One of those parts is lowered as one by a step and by a
  quarter of a step. No relation is written between the two, and the
  instants of the parts are those of the medium down to its new rest,
  whose period has moved by three thousandths or more. A whole step up
  brings the two parts within a quarter of a period: a relation is
  written, and the two records part.
- *Related parts.* Eight units whose rates step down by 0.6 settle in
  parts of 3, 3 and 2 with six related pairs between them. With their
  own level the parts give the period within `2e-3` and the lags within
  `1e-2`, and neither exactly.
- *An arc.* A ring of 12 units settles in arcs of 7, 2 and 3. Six units
  have no pair outside their arc and keep their rate, and the units at
  the ends move by whole steps. No arc of several units rests alone at
  its rates, and the arcs taken as units miss the period of the ring by
  more than a hundredth.

<a id="floor-rule-parts-seen"></a>
## Seen before the declared reading

Pilots of 2026-12-09, from the starts 0 and 1, which no declared table
uses.

- *A first reading of a part,* with the level of a unit, its mean form
  and the mean steps of its units. On a ring of 12 units in arcs of 7, 2
  and 3 the first arc emits 0.06 of a period late, and two arcs end
  emitting as one.
- *Three readings on five media.* 80 runs of a ring of 12 and of 24
  units, of a regular medium of 20, of a complete one of 12 and of a
  torus of 36, of which 48 settle in several parts. On the complete
  medium the part with its own level gives the period and the lags of
  the medium exactly, in six runs of six. On the other four the cut is
  never even: the parts taken as units lose the cut in 32 runs of 42,
  and miss the period by three thousandths to six hundredths in the
  others. A reading in which a part keeps the rate of each of its
  units, each with its own steps, loses the cut in 27.
- *The level without the gate.* The rest of a part alone was first
  asked that every unit take its period, as the remesh asks. Three
  parts of 11 units were refused a level that way, and are exact
  without it: in the medium the rates step inside a cycle, and every
  unit takes the period.
- *Larger complete media.* Of 32 runs at 24 and 36 units none settles
  in several parts: 16 emit as one and 16 keep moving.
- *Complete media of 6 to 20 units,* 240 runs. 133 settle in several
  parts. In the 112 whose parts hold no relation the part with its own
  level is exact. In the 21 with related parts it keeps the cut and
  gives the period within `5.1e-3` and the lags within `1.3e-2`.
- *Where a part is placed.* Placed at its mean form a part first emits
  `3e-4` of a period off, and comes to the exact rest. Placed at the
  stage of its rest it emits at the instants of its units from the
  first.
- *Pushes.* A push of one step leaves the parts apart, with no relation
  written between them and no refusal, in four cases in ten of the
  rehearsal, and a quarter of a step in seven. The others bring two
  parts within a quarter of a period, where a relation is written.
- *The medium of parts from new starts* settles as its parts apart
  again in most runs, and in sets of several parts in few.

**A rehearsal of the whole table.** The module of the table below ran
its 240 runs from the starts 0 and 1, in 13 minutes 24 seconds with
eleven workers of one thread each. It ran before two additions that
change no number: its runner was split in two, and one flag is stored
for each push. The eight criteria hold: a part with its own level is
exact at rest and in its instants in 111 even cuts of 111 with no
relation between parts, the level of a unit misses in 111 of 111, the
21 cuts with related parts stay near, the 36 settled cuts of the media
of few pairs are uneven and give no unit, 721 pushes of 721 keep the
parts with their medium, and the step taken again is exact in 10 cases
of 10.

<a id="floor-rule-parts-reading"></a>
## The reading, declared before any run

**The table.** 240 runs under the write read on the circle of the pair,
with the exchange on the pairs of the medium. Four media in which every
pair can relate, of 6, 8, 12 and 16 units, at a full conductance of 0.1
and of 0.3, a share of the write of one and of a tenth, the six sets of
rates of the earlier grids and the starts 2 and 3: 192 runs. Three
media of few pairs, a ring of 24 units, a torus of six by six and a
regular medium of 20 units with three pairs each, at the same
conductances and shares, with rates that step down by 0.3 in all or are
drawn within 0.15, and the same starts: 48 runs. Each run has the
windows and the stretch of the declared grids.

**What is read.** A settled run is followed over 150 cycles more. Where
it keeps its cut: the sizes of its parts, the pairs between them, their
steps, whether the cut is even, the pairs between parts that hold a
relation, the spread of the rates inside a part and the units with no
pair outside their part. Its parts are then run as units from the same
instant, placed at their stage, with the level of a unit and with their
own: how far their instants stand from those of the medium over 20
cycles, and their rest after 150 against that of the medium. For an
even cut each part is pushed as one by 1 and by 1/4 of a step, down and
up, and the medium and its parts are followed over 30 cycles: whether
the parts stay whole, the largest relation that two of them hold, the
refusals, and how far the instants stand. And the medium of its parts
is run from the starts 4 and 5, with no relation and no memory, through
the windows and the stretch: where it settles in sets of parts, the
sets are taken as units in turn and run against it.

| Regularity | Criterion |
| --- | --- |
| L1. A part with its own level, at rest | In every even cut whose parts hold no relation, the parts give the period of the medium and the lag of each part within `1e-9` of a period. |
| L2. Its instants | In every such cut the parts emit as the medium does over the first 20 cycles, each instant within `1e-9` of a period. |
| L3. The level of a unit misses | In nine such cuts in ten whose parts hold unlike rates, the parts with the level of a unit lose the cut or miss the period by more than `1e-6` of it. |
| L4. Related parts: near | In nine even cuts in ten with a relation between two parts, the parts with their own level keep the cut and give the period within `1e-2` and the lags within `3e-2` of a period. |
| L5. Few pairs: no even cut | No settled cut of a medium of few pairs is even. |
| L6. No unit on an uneven cut | In nine uneven cuts in ten the parts with their own level lose the cut or miss the period by more than `1e-3` of it. |
| L7. A part pushed as one | In every push of an even cut with no relation between parts after which the medium keeps its parts whole, holds no relation between them and has no refusal, in it or in its parts, the instants of the parts are those of the medium within `1e-6` of a period over the 30 cycles. |
| L8. The step taken again | Wherever a medium of parts settles in sets that hold no relation, one of them of several parts, the sets give its period and its lags within `1e-9` of a period. |

Recorded with no criterion: by medium, how the runs end; the even cuts,
those with related parts and the uneven ones; the parts of a cut and
their steps; the parts of uneven cuts that have no rest alone; the
pushes by their size, by whether they leave the parts apart and by
where the medium and its parts end; how the media of parts settle from
new starts; and what the parts of uneven cuts miss.

**How the reading is decided,** by the kind of cut. For the even cuts
whose parts hold no relation the first outcome of the
[program](RESEARCH_PROGRAM.md#research-current-question) holds if L1,
L2 and L7 do: the parts follow the law of the units with other numbers,
which are the size, the count of a pair and the level. L3 then says
that the level is one of them, and L8 that the step is taken again. For
the even cuts with related parts L4 gives the first outcome with an
error, whose size is reported. For the uneven cuts the third outcome
holds if L5 and L6 do: the parts are units under no law at hand, and
what breaks it is a part with units inside it and at its boundary. Parts
of uneven cuts that gave the period within a thousandth in more than
one run in ten would be reported as found, between the second outcome
and the third.

**Stated before the runs.**

- The eight are expected to hold. L1, L2, L7 and L8 follow from the
  proposition under premises that the reading checks, so they are read
  as checks of it, and L3 to L6 hold in every case of the rehearsal.
- About 110 even cuts with no relation between parts are expected,
  about 20 with related parts and about 36 uneven ones, with about 700
  pushes read and about ten cases of the step taken again.
- With related parts the period is expected within `6e-3` and the lags
  within `2e-2`.
- So the first outcome is expected on the media in which every pair can
  relate, and the third on the media of few pairs.
- Not known: whether a declared even cut holds a part with no rest
  alone; whether a cut with related parts is lost by its parts; how
  many media of parts settle in sets.

**The duration.** Measured before launching, on the rehearsal: 13
minutes 24 seconds for the 240 runs with eleven workers of one thread
each. The table is estimated at 12 to 17 minutes.

<a id="floor-rule-parts-outcome"></a>
## The outcome of the reading

The 240 runs were read once, on 2026-12-09, in 12 minutes 54 seconds
with eleven workers of one thread each, where 12 to 17 minutes were
stated. None broke.

| Regularity | Outcome |
| --- | --- |
| L1. A part with its own level, at rest | 111 even cuts of 111. Holds: the period within `3.1e-14` of it and the lags within `2.1e-14`. |
| L2. Its instants | 111 cuts of 111. Holds: every instant within `1.2e-13` of a period. |
| L3. The level of a unit misses | 111 cuts of 111. Holds: the parts lose the cut in 26, and miss the period by 0.025 to 0.19 of it in 85. |
| L4. Related parts: near | 19 cuts of 19. Holds: the period within `5.1e-3` and the lags within `1.4e-2`, and no period nearer than `1.8e-4`. |
| L5. Few pairs: no even cut | 40 settled cuts of 40. Holds. |
| L6. No unit on an uneven cut | 39 cuts of 40. Holds: the parts lose the cut in 23 and miss the period by more than a thousandth in 16. |
| L7. A part pushed as one | 686 pushes of 686. Holds: every instant within `1.5e-13` of a period. |
| L8. The step taken again | 16 cases of 16. Holds: the period and the lags within `1e-14`. |

**The first outcome where every pair can relate, the third on the media
of few pairs.** On the four media in which every pair can relate every
settled cut is even, and the parts follow the law of the units with
other numbers: a size, pairs that are counted and a level of their own.
Where the parts hold no relation the medium of the parts gives the
instants of the medium, at its rest, through a push of a part as one and
again from one level to the next. Where two parts hold a relation it
gives the period within five thousandths. On the three media of few
pairs no settled cut is even, and the parts taken as units lose the cut
or miss the period: they are units under no law at hand.

**Recorded.** These counts were written by a script made before the runs
were read.

- *How the runs end.* Of the 192 runs of the media in which every pair
  can relate, 130 settle in several parts, 39 emit as one and 23 keep
  moving: 47, 41, 29 and 13 settle at 6, 8, 12 and 16 units. Of the 48
  runs of the media of few pairs 40 settle in several parts: 12 of the
  ring, 13 of the torus and 15 of the regular medium. Every settled run
  keeps its cut over the 150 cycles, and none has a refusal.
- *The even cuts.* 130, all on the media in which every pair can
  relate: 81 of two parts, 45 of three, two of four, one of five and one
  of six. In 111 the parts hold no relation, and in 19 some do, 11 at
  eight units and eight at 12, on 16 to 29 pairs in a hundred of those
  between parts.
- *With no relation between parts.* No part lacks a rest alone. The
  rates inside a part differ by a factor of 1.07 to 1.6, 1.2 in the
  median. With the level of a unit the parts lose the cut in 26 cuts,
  and in the other 85 they miss the period by 0.025 to 0.194 of it,
  0.068 in the median.
- *With related parts.* No cut is lost. The period is missed by `1.8e-4`
  to `5.1e-3` of it, `8.9e-4` in the median, and a lag by `1.2e-3` to
  `1.4e-2` of a period.
- *The uneven cuts.* 40, all on the media of few pairs. On the ring the
  12 cuts are of two arcs: the arcs taken as units lose the cut in
  seven, and miss the period by `2.1e-3` to `5.6e-2` in five. On the
  torus they lose it in five cuts of 13 and miss the period by `9.8e-4`
  to `5.5e-2` in eight. On the regular medium they lose it in 11 of 15
  and miss the period by `7.1e-3` to `2.1e-2` in four. Of the 110 parts
  of several units of those cuts, 35 have no rest alone at their rates,
  in 19 cuts.
- *The steps of a part, by its size.* Where every pair can relate a
  part takes, at an emission of all the others, as many steps as there
  are units outside it: 15 for a unit of the medium of 16, one for a
  part of 11 of the medium of 12. At an emission of one other part it
  takes up to 11. On the ring an arc takes two steps over its units:
  two for a unit alone, 0.087 for an arc of 23. On the torus a part
  takes four steps as a unit alone and 0.39 at 31 units, and on the
  regular medium three and about a half at 15.
- *The pushes.* 1,008 pushes of the 111 cuts. After 686 the medium
  keeps its parts whole and apart, with no refusal: 123 and 124 of the
  252 pushes of a whole step, down and up, and 218 and 221 of those of
  a quarter. A relation is written between two parts after 128 pushes
  of a step each way and after 32 and 31 of a quarter. The medium and
  its parts both come to a rest after 743 pushes, and both end emitting
  as one after 88.
- *The step taken again.* Of the 260 media of parts run from new starts
  228 settle with their parts apart again, 17 with a set of several
  parts, ten emit as one and five keep moving. In 16 of the 17 the sets
  hold no relation, and the sets taken as units give the period and the
  lags of the medium of parts. In the other one, of five sets with six
  related pairs of 14 between them, they give the period within
  `3.6e-4` and the lags within `7.5e-3`. The largest set of several
  parts holds seven units, and takes nine steps at an emission of the
  part of nine that stands apart from it.

**Read after the outcome.** None of this was declared. A second script
read the kept runs again and ran none.

- *The uneven cuts whose parts keep the cut.* 17 of the 40: 15 of the 22
  cuts of two parts, two of the four of three parts, and none of the 14
  of four parts or more. They miss the period by `9.8e-4` to `5.6e-2` of
  it and a lag by `5.4e-3` to 0.35 of a period. The one within a
  thousandth is a torus in parts of 12, 3 and 21 units, with eight of
  its 20 pairs between parts related.
- *A relation between the parts does not tell.* In the six uneven cuts
  whose every pair between parts is related the parts miss the period
  by `2.1e-3` to `5.5e-2`, and in the ten kept cuts with none by
  `7.1e-3` to `5.6e-2`.
- *Inside and boundary.* On the ring 20 or 21 units of 24 have no pair
  outside their arc. On the torus 3 to 56 units in a hundred have none,
  31 in the median, and on the regular medium 5 to 45, 20 in the
  median. Two units of one part differ by one pair with another part in
  24 cuts, by two in 14 and by three in two.
- *Where a push ends.* The medium and its parts end alike, both at a
  rest, both as one or neither, after 980 pushes of the 1,008. Of the
  92 pushes after which the medium emits as one, its parts do after 88.
- *The sets.* Of the 17 media of parts that settle with a set of
  several parts, ten are of the medium of six units, four of that of
  eight, one of that of 12 and two of that of 16, and each such set is
  of two parts.
- *The same numbers.* Solved after the reading, on a case that it does
  not hold. Each unit of a column of a torus has one pair with each
  neighbour column, so a column of alike units takes one step, as a unit
  does, and holds with a neighbour one full conductance for each of its
  units. A torus of six by six whose columns hold alike units emits at
  the instants of a ring of six units with the rates and the forms of
  the columns, over 300 instants. The law is then itself again with the
  numbers of a unit: the steps stay where every unit of a part has one
  pair with each part beside it.
- *Solved again.* The [tests](../tests/operators/test_floor_part_units.py)
  solve two declared runs again from what the reading stored, under the
  slow marker: six units in three parts of two, with their pushes and
  the step taken again, and the ring in an arc of 23 units and a unit.

**Against what was stated before the runs.**

- The eight regularities were expected to hold, and they do.
- About 110 even cuts with no relation between parts were expected,
  about 20 with related parts, about 36 uneven ones, about 700 pushes
  read and about ten cases of the step taken again. They are 111, 19,
  40, 686 and 16.
- With related parts the period was expected within `6e-3` and the lags
  within `2e-2`. They are within `5.1e-3` and `1.4e-2`.
- The first outcome was expected on the media in which every pair can
  relate and the third on the media of few pairs. So it is. One uneven
  cut of 40 gives the period within a thousandth, where the rehearsal
  had none.
- What was not known. No declared even cut holds a part with no rest
  alone. No cut with related parts is lost by its parts. 17 media of
  parts settle with a set of several parts, and ten more emit as one.

**What this decides.** The exchange gives a part its steps, and whether
the medium of the parts is the law again is decided by the cut.

A unit of a part rises, at an emission of another part, one step for
each of its pairs with that part. Where every unit of a part has as
many, the part takes them as one. Its units then keep the ratios of
their rates, its inside has one shape, and the part is a unit of the
law with three numbers of its own: its size, the count of its pairs
with another part and its level. With those numbers the medium of the
parts emits at the instants of the medium, in every declared cut of
that kind whose parts hold no relation, and it answers a push on a part
as the medium does. The level of a unit does not do: the level that the
remesh gives a domain is the number that the law changes. The same
holds from the parts to the sets of parts that a medium of parts forms.

The numbers do not come to rest. The steps of a part are the pairs of
its units outside it. Where every pair can relate they are the units of
the other part, up to 11 in the reading where a unit takes one, so the
exchange and the full conductance of a pair grow with each level, until
a medium is one part. Where a unit has few pairs they fall with the size
of the part, as two over its units on a ring.

On the media of few pairs the parts are no units. No settled cut there
is even: a part holds units with no pair outside it, which keep their
rates, and units at its boundary, which step at every emission of a
neighbour. The ratios of the rates inside it move with the counts of
its neighbours, and a third of those parts would not emit as one alone
at their rates. Such a part is held by the exchange across its
boundary, and it is not defined without the parts around it. The media
on which the lags, the windings and the pushes of the earlier readings
have a distance are of that kind.

What stays supplied. The medium, and with it whether a cut can be even.
The cut, which the start decides. The rise. The level of a part is not
supplied: it follows from the rates of its units and from their full
relations.

What the outcome hands on. To identity (E2): a part of an even cut is a
unit that a later step may take as an object of the next level, with
its numbers, and a part of an uneven cut is not one without its
neighbours. To objects (E6): on a medium of few pairs a part is an
inside that keeps its rates and a boundary that steps. To the rates
(E1): the exchange of the parts keeps the product of their rates, each
to the power of its size, and it is not the same from the two sides of a
pair: the smaller part takes more steps. To nearness (E4): the cuts on
which the law is itself again are those of a medium in which every pair
can relate, and a medium with a distance has none in the reading. To the
supplied numbers (E10): the size, the count of a pair and the level of
a part are derived from the cut, and no value of them stays from one
level to the next.

Limits. One table of 240 runs. The media in which every pair can relate
have 6 to 16 units: at 24 and 36 no pilot run settles in several parts.
The media of few pairs are three, with two sets of rates. The cuts are
those that the stretches give, the rest is read after 150 cycles, and
the pushes are of a step and of a quarter of a step. The step is taken
again on 17 sets of two parts, of nine units at the most. The fourth
statement is proved at the rest of the inside of a part: that the inside
comes there is seen in every declared cut and not proved. What a part
with its own level misses where two parts hold a relation is read and
not derived, and no law is derived for a part of an uneven cut. The runs
are those of the exact model.

<a id="floor-rule-parts-adopted"></a>
**Adopted on 2026-12-09.** Under the owner's delegation of that day the
remesh of the set carries the exchange: a domain takes, at an emission
of another one, as many steps as each of its units has pairs with it,
its level is that of its rest alone, with no unit asked to take the
period of that rest, and a cut that is not even is not remeshed. The
steps and the level are derived and add no number. What it costs: a
medium of few pairs has no remesh under the exchange in any declared
run, which is what the reading finds. The research law keeps its
defaults, and the steps are an option of it.

<a id="floor-rule-parts-engine"></a>
## Executed in the research law

The [remesh](../src/tnfr/research/floor_domains.py) of the research law
gives, with the option `exchange`, the steps of the medium of the
domains: for two domains with pairs of the medium between them, the
pairs of each unit of the first with the second. It refuses a cut whose
domains hold units with different numbers, and a remesh of a remesh
takes the steps of the first and gives those of the sets. The
[law of resonant relations](../src/tnfr/research/floor_resonance.py)
takes them as `exchange_steps`. Once an instant has closed, a unit of a
pair that did not emit executes the registered Expansion at the rise to
its own steps, with its form part off, and then the registered
Coherence, and the emitter executes the registered Silence at the
reciprocal of the rise to its own. Every stage runs under the live
grammar of the graph. Neither law is canonical, and the steps, the level
and the refusal are rules of the research law.

The [tests](../tests/operators/test_floor_part_units_engine.py) take
five units, every pair of which can relate, that the exact model
settles in parts of two and of three with no relation, at a full
conductance of 0.1. The remesh gives the part of two three steps and
the part of three two, a pair of six times the full conductance and the
levels 0.3130 and 0.3115 above the sink, where a unit has 0.2910: those
of the exact model of the parts. Over 1.4 turns the law runs two
instants of the medium of the domains, and over 3.6 turns six, in a test
with the slow marker. Each domain emits alone at the instant of the
exact model within `1e-6` of a turn, takes three steps or two at each
emission of the other and lowers as many at its own, with the rates of
the exact model within `1e-9` of them, and no relation is written. A
ring of six units in two arcs of three is refused its steps, and in
units taken two apart it is given two each way. Six units in three
parts of two, and those in sets of two parts and of one, have the steps
of the cut into the sets: two and four.

Limits. One case of five units, over three periods, with a step of 0.02
of a turn for the flow. The remesh of the research law places a domain
at its mean form, so the law is set against the exact model of the
parts from the same remesh, and a medium is set against its parts in
the exact models.

<a id="floor-rule-parts-attribution"></a>
## What the repository already held

Noted on 2026-12-09 by the [survey](FLOOR_RULES.md#floor-rule-survey-held)
of the rules that the set lacks. Between two instants the forms of the
set follow the form row of the engine on the relations of the medium.
The [chapter on scale](TNFR_SCALE_GEOMETRY_AND_BRIDGE.md#1-pure-epi-coarse-graining)
states the condition under which that row closes on the means of the
parts of a cut: the forms that are constant on each part are kept by
the flow, `A P = P A_bar` in its notation, and the engine holds a
[certificate](../src/tnfr/physics/structural_morphism.py) of it. For
alike units on an even cut that condition is the flow of the third
statement of [Proposition 62](#floor-rule-parts), which this chapter
proved again without reading it. Where the condition fails, the
[chapter on derived memory](DERIVED_EPI_MEMORY.md#3-exact-elimination-including-the-initial-hidden-state)
gives the law of the means exactly, with a memory kernel that the
inside of each part fixes and a source from the inside at the start:
the form of the law of a part of a cut that is not even, for its flow.
Both chapters state that they do not cover events. What the proposition
adds is the events, the steps of the exchange, the level of a part and
the reading. The
[tests](../tests/operators/test_floor_rule_survey.py) of the survey run
the certificate on five cuts.
