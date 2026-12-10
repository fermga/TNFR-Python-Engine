# The currents of turns of the floor rule set

This chapter belongs to the [floor rule set](FLOOR_EMISSION_ORGANIZATION.md),
whose [ledger](EMERGENCE_LEDGER.md) tracks its stages. The set is not
canonical, and neither is any rule stated here. Each statement is marked
as proved, as solved or observed on a model at stated parameters, or as
open.

Under the exchange on the pairs a medium has one rhythm, and
[no turn keeps going](FLOOR_WINDINGS.md#floor-rule-cycles): a place that
winds rests, or comes back within a long cycle. With supplied rates, and
with the exchange on the relations, a medium can hold units of several
rhythms. This chapter asks what the windings of the stages do there. It
derives the current of turns that two rhythms drive across a pair,
reads units that emit alone, and declares a reading of a torus under
those two laws, with its [outcome](#floor-rule-currents-outcome). It
answers to obligation E6 of the
[generative chain](EMERGENT_ONTOLOGY.md#generative-chain), and to E1 for
what each reading of the exchange gives up. It then asks
[what a push on the rate of a unit carries](#floor-rule-pushes), derives
an edge and a count of turns, and declares a reading of pushes, with
its [outcome](#floor-rule-pushes-outcome), which answers to E7. The
[tests](../tests/operators/test_floor_turn_currents.py) use
[exact models](../tests/operators/_floor_turn_currents.py), and no engine
code runs in them.

<a id="floor-rule-currents"></a>
## The current of turns across a pair

**Definitions.** The *emissions* of a unit over a stretch are their
count, and its *rhythm* there is that count over the duration of the
stretch. A crossing of a pair takes one turn from one of its two faces
and gives it to the other, by the second statement of
[Proposition 53](FLOOR_WINDINGS.md#floor-rule-moves). What a pair
*carries* toward a face over a stretch is its crossings that give that
face a turn, less those that take one from it. Write `S` for the largest
stage at which a unit stands in the stretch. A *stay* of a turn on a
face runs from the carry that leaves the face a winding to the carry
that takes it away. Two units hold *one stage* when they emit at the
same instants.

**Proposition 55 (the current of turns).** On a medium of which every
pair lies on two faces that follow it in opposite senses:

1. *What a pair carries.* Over any stretch a pair carries, toward the
   face that follows it from the unit that emits less to the unit that
   emits more, the difference of the emissions of its two units, within
   `2 S + 1` turns. In the mean it carries the difference of their two
   rhythms in each unit of time, and a pair of two units of one rhythm
   carries nothing.
2. *Around a unit.* Each face around a unit follows two of its pairs,
   one toward the unit and one away from it. The turns that the pairs
   of a unit carry therefore go around it: in one sense where it emits
   more than its neighbours, and in the other where it emits less. The
   current of turns runs along the boundaries between sets of one
   rhythm, and what the pairs of a face carry toward it adds up to
   nothing in the mean.
3. *A turn stays only where the counts stay.* While a face holds a
   turn none of its pairs crosses, so from the start of the stay the
   emissions of two neighbours of the face move apart by less than
   `2 S + 1`. A place on a face whose units hold two rhythms leaves it
   within about a beat of them: it hops, or it is undone. Under several
   rhythms a place that lasts is a place that travels.
4. *How often a face winds.* The winding of a face is the whole number
   nearest the sum of its steps but one. Where the stages of its units
   drift past each other evenly, a face winds a quarter of the time if
   three stages meet at it, two neighbours holding one, and a third of
   the time if four do, as often in each sense.
5. *Units alone.* Where the count clock of one unit of a pair gains on
   the other and never falls back, every crossing of the pair goes one
   way. Units that emit each at a period of its own, with no law
   between them, are such. They hold the current of the first statement
   and the shares of the fourth.
6. *One rhythm.* With one rhythm the emissions of two units stay within
   a bound, and so does what a pair carries, by the first statement of
   [Proposition 54](FLOOR_WINDINGS.md#floor-rule-cycles). The exchange
   on the pairs, which gives a medium one rhythm, leaves no current.

*Proof.* (1) The difference of the count clocks of the two units moves
over the stretch by the difference of their emissions plus that of the
moves of their two stages, each of which lies between zero and `S`. The
whole number nearest that difference moves with it within one, and it
moves by one at each crossing. When the first unit gains on the second,
the step of the face that follows the pair from the second to the first
falls until the crossing and rises by one there: that face gains the
turn. (2) By the first statement on each pair of the unit, with the
sense in which each face follows it. A face holds one turn at most, so
over any stretch it gains as many turns as it loses within two. (3) A
crossing of one pair of a face changes its winding. Two pairs of a face
that winds do not cross at one time, for the stages that would let them
leave the face two stages only, and such a face does not wind. So the
difference of the count clocks of two neighbours of the face moves by
less than one during the stay. (4) Around the face the steps add up to
the winding, and the last step is minus the sum of the others taken
within a half: their sum plus that is the whole number nearest it.
With stages that drift evenly the steps but the last are drawn evenly
and apart between minus a half and a half. Two of them add up to more
than a half, in size, a quarter of the time, and three of them a third
of the time. Two neighbours of one stage leave a step of nothing. (5)
The difference of two count clocks that never fall back on each other
passes each whole number and a half once. A unit that emits when its
stage reaches one has a count clock that runs at one pace and never
jumps. (6) Stated there.

**What the proposition leaves open.** Which rhythms a law leaves its
units, and where their sets meet: a current shows as places only where
three stages meet. Whether the stages of units of two rhythms drift
past each other evenly under a law, or linger: the share of the time
that a face winds tells. How long a place lasts and how far it goes.

**Solved on cases.** The
[tests](../tests/operators/test_floor_turn_currents.py) hold each.

- *Units alone at several rhythms.* Thirty-six units on a torus of 6 by
  6, each emitting at a period of its own between 0.8 and 1.25, with no
  law between them. Over 120 emissions of the slowest, every pair
  carries the difference of the emissions of its two units within two
  turns, 54 pairs carry ten turns or more, and no crossing goes back.
  Places are made 469 times and undone as often, they hop 940 times,
  and one stands six faces from where it began.
- *Units alone at one rhythm.* The same units at one period: no pair
  is crossed, and the faces that wind keep their turn through the
  stretch.
- *The share of the time,* under the slow marker. Units alone, in pairs
  of one stage in every other row, each part at a period two percent
  from the next. The 18 faces where three stages meet wind 0.250 of the
  time and the 18 where four meet 0.329.
- *The whole number nearest a sum.* On 200,000 draws of even stages the
  winding of a face of three stages, and of four, is the whole number
  nearest the sum of its steps but one. It is not zero in a quarter and
  in a third of the draws, as often in each sense.
- *The law with supplied rates.* On a ring of six units it emits at the
  instants of the law with the memory, the gate and the write, counts
  the emissions and moves no rate.
- *A run of the torus with supplied rates,* under the slow marker, at
  `kappa = 0.3` with drawn rates. Its units hold six rhythms, in sets
  of two to 15. Over 120 emissions of the slowest, 42 pairs carry ten
  turns or more, each within one turn of the difference of the
  emissions of its two units, and at most 12 crossings in a hundred of
  such a pair go back. Places are made 423 times, undone 427 and hop
  661 times. Fourteen last three periods or more, and each of those
  stands two faces or more from where it began.

<a id="floor-rule-currents-seen"></a>
## Seen before the declared reading

**A first look.** Twelve runs of the torus from the seed 0, six with
supplied rates and six with the exchange on the relations, were read
before anything was derived. They showed pairs that carry up to 220
turns in one sense, places made and undone by the thousand with drawn
supplied rates, and nothing carried with stepped rates or with the
exchange on the relations.

**Two pilots.** The 24 cells of the torus under each of the two laws,
from the seeds 0 and 1, which the declared reading does not use: 96
runs, each followed over 400 emissions of its slowest unit.

- In all 96 the windings that the carries give are those read anew at
  every instant, every pair carries the difference of the emissions of
  its two units within two turns, and no stay of a turn sees the
  emissions of two neighbours of its face move apart by more than two.
- *Supplied rates.* 47 runs of 48 hold several rhythms, up to 20 sets
  of one rhythm, and one emits as one. 31 carry, and in 28 of them a
  place stands two faces or more from where it began, up to six. The
  17 that carry nothing hold one to five sets.
- *The exchange on the relations.* 25 runs of 48 hold several rhythms,
  two to seven sets, and 23 hold one. Seven carry. In two of them, both
  from the seed 1, a place stands two faces or more from where it
  began.
- *A pair that keeps going is also crossed back.* With supplied rates
  up to 56 crossings in a hundred of such a pair go against its
  current. A unit emits at a stage of up to 1.3, so its count clock
  runs past its next count and falls back at its emission. Under the
  exchange on the relations a unit emits at the stage one, and no
  crossing goes back.
- *Places.* With supplied rates a run that carries makes and undoes
  tens to thousands of places. A place made and undone lasts 0.36
  to 1.67 periods at the median of a run, and 22 at the most. On four
  runs of the seed 1, 47 to 333 places last three periods or more, 2 to
  26 in a hundred, and 45 to 250 of those stand two faces or more from
  where they began.
- *The share of the time,* read on the seed 1 only. The 132 faces where
  three stages of three rhythms meet wind 0.239 of the time, and the 89
  where four meet 0.304. All of them are with supplied rates.

<a id="floor-rule-currents-reading"></a>
## The reading, declared before any run

**The table.** The torus of 6 by 6 units under two laws: supplied
rates, and the exchange on the relations. For each, `kappa` of 0.1 and
0.3, shares of 1 and 0.1, the six kinds of rates of the grids and the
seeds 2, 3 and 4: 144 runs. They are the cells and the starts of the
[reading of the windings](FLOOR_WINDINGS.md#floor-rule-windings-reading),
which ran them under the exchange on the pairs.

**What is read.** A run is carried through the twelve windows of the
grids and then followed in its stages while its slowest unit emits 400
times. Every carry is logged with its time and its two faces. Read from
it: the emissions of every unit; for every pair, the turns that it
carries against the difference of the emissions of its two units; for
every stay of a turn on a face, the most that the emissions of two
neighbours of the face move apart during it; the places, with the
periods that they last and the faces that they stand from where they
began; and for every face where three stages of three rhythms meet, or
four of four, the share of the time that it winds. Two rhythms are
taken apart when the emissions of their units differ by ten or more
over the stretch.

| Regularity | Criterion |
| --- | --- |
| C1. Followed | In every run, at every instant, the windings that the carries give are those read anew on the count clocks. |
| C2. What a pair carries | In every run every pair carries the difference of the emissions of its two units within `2 S + 1` turns, with `S` read on that run. |
| C3. A turn stays where the counts stay | In every run no stay of a turn on a face sees the emissions of two neighbours of the face move apart by more than `2 S + 1`. |
| C4. Places travel | Under a law, of the runs that carry, one in four or more holds a place that stands two faces or more from where it began. |
| C5. The share of the time | Over the runs together, the faces where three stages of three rhythms meet wind a quarter of the time, and those where four meet a third, each within 0.05. |

Recorded with no criterion, for each law: the runs by their sets of one
rhythm; those with a pair that carries ten turns or more, with a carry,
with a hop and with a place that travels; the carries by what they do
and by the faces between their ends; the places by how they begin and
end, those that last no time, the periods that the others last, and
those that last three periods or more with how many of them travel; the
share of the instants with a face that winds; and the longest stay of a
turn on a face.

**How the reading is decided.** The
[program](RESEARCH_PROGRAM.md#research-current-question) names three
outcomes, and the reading decides between them for each law. If C1
fails, the stages cannot be followed where rhythms differ: the third.
If C1 and C2 hold and C4 holds under a law, turns keep going there and
places travel: the first, a motion with a pace at the price of a common
time. If C1 and C2 hold and no run of a law carries, or C4 fails under
it, parts of several rhythms carry nothing or their places stay where
they are made: the second. C2 and C3 check the proposition, and a
failure of either names a statement that does not hold on the model.
C5 says whether the stages drift evenly under the laws, as those of
units alone do, and does not change the outcome.

**Stated before the runs.**

- C1, C2 and C3 are expected to hold in every run.
- With supplied rates nearly every run is expected to hold several
  rhythms and about two in three to carry. C4 is expected to hold
  there, with a place that travels in about nine runs in ten that
  carry: the first outcome.
- With the exchange on the relations about half the runs are expected
  to hold several rhythms and about one in seven to carry. Whether C4
  holds there is not known: two of the seven such runs of the pilots
  hold a place that travels.
- C5 is expected to hold, with both shares a little under those of
  even stages, and the share of four stages nearest to failing.
- With supplied rates a few places in a hundred, up to a quarter, are
  expected to last three periods or more, and most of those to travel.
- Not known: whether a run with stepped rates of the narrower step
  carries; the most faces that a place goes; whether a run under the
  exchange on the relations holds a face where three rhythms meet.

**The duration.** Measured before launching, on the pilots: 386 seconds
for 48 runs with eleven workers, of which a run takes 40 to 90 seconds
for its windows. The table of 144 runs is estimated at 18 to 22 minutes
with eleven workers.

<a id="floor-rule-currents-outcome"></a>
## The outcome of the reading

The 144 runs were made and read once, on 2026-12-08, in 17 minutes and
a half with eleven workers. None broke.

| Regularity | Outcome |
| --- | --- |
| C1. Followed | 144 runs of 144. Holds. |
| C2. What a pair carries | 144 of 144: every pair of every run carries the difference of the emissions of its two units within two turns. Holds. |
| C3. A turn stays where the counts stay | 144 of 144: during no stay do two neighbours of its face move apart by more than two emissions. Holds. |
| C4. Places travel | With supplied rates, 42 of the 49 runs that carry. Holds. With the exchange on the relations, two of 11. Fails. |
| C5. The share of the time | 0.242 on the 376 faces where three stages of three rhythms meet, and 0.316 on the 259 where four meet. Holds. |

**With supplied rates the first outcome holds, and with the exchange on
the relations the second.** With supplied rates every run holds several
rhythms, turns keep going across the pairs between them, and in 42 runs
places travel, up to the farthest face of the torus. No such run has a
common time. With the exchange on the relations 32 runs hold several
rhythms and turns keep going there too, but only 11 runs carry, their
places last under two periods, and in nine of the 11 no place stands
two faces from where it began.

**Recorded.**

| | Supplied rates | The exchange on the relations |
| --- | --- | --- |
| Runs | 72 | 72 |
| Of several rhythms | 72 | 32 |
| Sets of one rhythm in a run | 2 to 20 | 1 to 6 |
| With a pair that carries ten turns or more | 72 | 32 |
| Most turns that a pair carries | 589 | 451 |
| With a carry | 49 | 11 |
| With a hop | 44 | 4 |
| With a place that travels | 42 | 2 |
| Hops, makings and undoings | 96,630, 56,497 and 56,486 | 634, 3,794 and 3,793 |
| Places made and undone | 112,724 | 7,582 |
| Of them, that last no time | 164 | 0 |
| That last three periods or more, and those of them that travel | 7,743 and 6,511 | 0 |
| Periods that a place made and undone lasts: the medians of the runs, and the most | 0.35 to 1.92, and 18.9 | 0.33 to 0.96, and 1.7 |
| Faces that a place stands from where it began, at the most | 6 | 3 |
| Most hops of a place | 19 | 2 |
| Periods of the longest stay of a turn on a face, by run | 0.7 to 11 | 0.3 to 1.0 |
| Largest stage at which a unit stands | 1.24 | 1.00 |
| Largest share of the crossings of a pair that go back | 0.74 | none |

**Against what was stated before the runs.**

- C1, C2 and C3 hold in every run, as expected.
- With supplied rates every run holds several rhythms, and 49 of 72
  carry, about two in three as expected. C4 holds there with a place
  that travels in 42 of the 49, as expected.
- With the exchange on the relations 32 runs of 72 hold several
  rhythms and 11 carry, about half and one in seven as expected. It
  was not known whether C4 holds there, and it fails.
- C5 holds, as expected, with both shares a little under those of even
  stages, and that of four stages the farther from its own.
- With supplied rates the places that last three periods or more are
  none to 23 in a hundred of those of a run, five at the median, and
  84 in a hundred of them travel, as expected.
- What was not known. No run with stepped rates of the narrower step
  carries. A place goes six faces, the farthest that the torus has.
  Under the exchange on the relations six faces meet three stages of
  three rhythms, and none meets four.

**Read after the runs.** None of this was declared. The counts come
from a script written before the runs were read.

- *Supplied rates by the kind of the rates.* At `kappa = 0.1` each of
  the 24 runs with drawn rates and of the six with the wider step
  carries and holds a place that travels. At `kappa = 0.3` the 12 with
  the wider spread do too, three of the 12 with the narrower spread
  carry and four of the six with the wider step, and in those seven no
  place travels. The 12 runs with the narrower step carry nothing at
  either conductance. They hold two to five sets of one rhythm, and
  12 to 30 of their pairs carry ten turns or more.
- *The shares by run.* In the runs with five such faces or more, the
  faces of three stages wind 0.23 to 0.26 of the time, and those of
  four 0.27 to 0.34.
- *Crossings that go back.* With supplied rates a tenth or more of the
  crossings of some pair that keeps going go back in 40 runs of 72.
  Under the exchange on the relations none does in any run, no unit
  refuses the period, and every unit emits at the stage one.
- *The three laws on the same cells and starts.* Under the exchange on
  the pairs the [reading of the windings](FLOOR_WINDINGS.md#floor-rule-windings-outcome)
  found 59 runs settled, 31 of them with places that rest, seven moving
  and six that emit as one, all of one rhythm. Of the 72 cells and
  starts, 39 carry with supplied rates only, ten under both laws of
  this reading, one under the relations only and 22 under neither.
- *The exchange counts the turns around a unit,* derived after the
  reading and held by a [test](../tests/operators/test_floor_turn_currents.py).
  On the pairs the rate of a unit takes one step for each emission of
  a neighbour less each of its own, by the second statement of
  [Proposition 49](FLOOR_RATES.md#floor-rule-rates). By the first
  statement above each of its pairs carries that difference in turns.
  So the steps that a rate has taken are the turns that have gone
  around its unit, as around a unit that emits less, within `2 S + 1`
  for each of its pairs. A rate that stays bounded leaves no current:
  the exchange on the pairs turns every current around a unit into a
  move of its rate against it. On the relations a pair exchanges by
  the relation that it holds, so a current keeps going across the pairs
  that hold none. On the torus from a start, over 1,500 instants, the
  steps of every rate are the turns around its unit within the bound
  on the pairs, and on the relations more than a hundred turns go
  around a unit with no such steps.

**What this decides.** A turn keeps going exactly where two rhythms
meet, and it is counted: a pair carries the difference of the emissions
of its two units. The currents go around the sets of one rhythm, and
places are how they show where three stages meet. With supplied rates
the torus holds up to twenty rhythms, and its places are made, travel
across it and are undone without end. Most of them last about a
period. Seven in a hundred last three periods or more, and most of
those travel. Units that emit alone, with no law between them, show
the same current and the same shares of the time, so this motion is
that of stages that are not held together. What the law adds is which
units share a rhythm, a share of the time a little under that of even
stages, and crossings that go back.

The three laws part as follows. On the pairs the exchange gives one
rhythm: places last and rest. With supplied rates there are many
rhythms: places travel and do not last. On the relations the exchange
leaves a few rhythms, with currents across the pairs that hold no
relation, and places that neither last nor travel. Under one rhythm a
place lasts without end and does not move, and with supplied rates
the longest-lived place lasts 19 periods. No law that was read holds a
place that travels and lasts without end.

What a place is not. It has no pace of its own. The current across a
pair follows the difference of two rhythms within the bound of the
first statement, so a change in the motion of a place is a change in
the rhythms around it.

What stays supplied. The medium and its faces, the start, and with
supplied rates the rates themselves, which fix where the sets of one
rhythm lie.

What the outcome hands on. To objects (E6): a motion with a pace, the
difference of two rhythms, in the laws that leave several, and the
reason why it and a lasting place exclude each other on a face: a turn
stays only where the counts stay. To rates (E1): what each reading of
the exchange gives up, and that on the pairs the rate of a unit counts
the turns around it. To time (E3): a medium with a current has no
common time. To resistance (E7): the thing whose answer to a push can
be read is a rhythm, since a place follows the rhythms around it with
no delay.

Limits. One torus of 36 units, 144 runs from three starts, followed
over 400 emissions of the slowest unit. Two rhythms are told apart by
ten emissions over the stretch, so sets that differ by less are taken
as one where the shares are read. The stage is the one that the memory
of the law gives, and an instant is read by the
[stated passage](FLOOR_WINDINGS.md#floor-rule-moves). Media with hubs
and sizes above 40 were not run.

<a id="floor-rule-currents-engine"></a>
## Two units of two rhythms in the research law

`run_floor_resonance` executes the law with the registered Expansion,
Coherence and Silence, under the live grammar
([rates](FLOOR_RATES.md#floor-rule-rates-engine)). A
[test](../tests/operators/test_floor_rate_exchange_engine.py) prepares
two units of rates one and 0.55 on a pair, with no exchange. Their
periods differ by more than a quarter, so the law writes them no
relation, and each emits at its own period within `1e-6`. Over 14
periods of the faster unit the whole number nearest the difference of
their count clocks only rises, by the difference of their emissions
within one turn.

Limits. Two units and one pair, which lies on no face: the test holds
the count of the first statement and no carry. No torus was run in the
research law.

<a id="floor-rule-pushes"></a>
## What a push on the rate of a unit carries

A place has no pace of its own: it follows the rhythms around it. What
would change its motion is then what changes a rhythm. This part pushes
the rate of one unit of a medium at rest and asks how the medium
answers: the least push that sets a turn going, the turns that a push
carries, and how both depend on the rhythm. It answers to obligation
E7 of the [generative chain](EMERGENT_ONTOLOGY.md#generative-chain).
The [tests](../tests/operators/test_floor_rate_pushes.py) use
[exact models](../tests/operators/_floor_rate_pushes.py), and no engine
code runs in them.

**Definitions.** A *push* multiplies the rate of one unit by a ratio,
from outside the law. With the exchange of capacity it is counted in
steps of the rise. A unit is *held* over a stretch when it emits as
often as each of its neighbours. A *turn around a unit* is one turn
carried by each of its pairs, the same way around it: the unit has
emitted once less than each neighbour, or once more. The *two edges* of
a medium of equal units that emits as one are the ratios between which
the medium, with one unit at that ratio of the rate of the others, has
a state of rest as one: the units at their level open every other one,
and every unit takes the period under the gate.

**Proposition 56 (what a push on a rate carries).**

1. *Held, nothing keeps going.* While a unit is held, each of its pairs
   carries `2 S + 1` turns at the most. A push that leaves the unit
   held sets no turn going.
2. *Two edges, with supplied rates.* A medium that emits as one holds a
   unit of another rate while it has a state of rest as one with it.
   For a slower unit of `k` pairs that state ends at the hold edge of
   [Proposition 48](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-starts)
   with its `k` neighbours opening it, the larger of 3/4 and
   `x_H(kappa k)`. For a faster one it ends where its neighbours, each
   opened by it alone, reach their own hold edge under the rhythm that
   it gives the medium: that rhythm stays under
   `1 / max(3/4, x_H(kappa))` times their rate. Between the two edges
   the medium carries a slower unit and follows a faster one.
3. *Beyond an edge, with supplied rates.* No rate moves, so the unit is
   let go for good, and each of its pairs carries the difference of the
   emissions of its two units without end.
4. *A turn moves a turn of steps, with the exchange on the pairs.* When
   a unit of `k` pairs emits once less than each of its neighbours, one
   turn goes around it, its rate rises by `k` steps and that of each
   neighbour falls by one. When it emits once more, the same holds the
   other way. The steps of all the rates add up to nothing. The
   exchange therefore answers a push in turns, and each turn around the
   unit takes `k` steps of the push back.
5. *Where the turns stop.* A push between the two edges leaves the
   medium as one, where the exchange moves no step: it carries nothing,
   and it stays. A push beyond an edge is answered by turns until the
   unit is held again.
6. *No scale.* Multiplying every rate by one number keeps every
   emission, every step and every turn, and divides every time by it.
   So the two edges are ratios, a push is counted in steps, and the
   answer of a medium to a push does not depend on its rhythm: only the
   time that it takes does, and it is counted in periods. The least
   change of a rate that lets its unit go is a share of that rate.

*Proof.* (1) By the first statement of
[Proposition 55](#floor-rule-currents), with emissions that are equal.
(2) By the fifth statement of Proposition 48 a unit that emits as one
with a set stays so down to its hold edge. It applies to a slower unit
among its neighbours, and to each neighbour of a faster unit, which
that unit opens alone. The state of rest as one of the whole medium
gives the two edges with what the zeroth order of that proposition
leaves out. (3) Without an exchange the rates are those supplied, and
the first statement of Proposition 55 counts what the pairs carry. (4)
By the second statement of
[Proposition 49](FLOOR_RATES.md#floor-rule-rates) the rate of a unit
takes one step for each emission of a neighbour that it does not share
and gives one for each of its own, and by its first statement the
steps add up to nothing. The first statement of Proposition 55 turns
those emissions into turns. (5) By the fourth statement of Proposition
49 an instant at which every unit emits exchanges nothing. (6) By its
fifth statement, whose proof does not use the exchange: the flow reads
a rate only in its product with a time, and the level, the write and
the gate read forms, stages and ratios of periods.

**What the proposition leaves open.** How many turns a push beyond an
edge carries before the unit is held again. A medium also holds a unit
apart from the others, at a lag or at a lead, beyond the edges of a
state as one, so the turns can stop before the rate is back between
them. Two bounds are told beforehand and left to the reading. At the
most, the least whole number of turns that takes the rate back between
the two edges. At the least, the least number that takes it back within
one turn of steps of the rate of the others, since the rate of a unit
apart moves by one turn of steps within each period. And what a medium
in several parts does, where the neighbours of a unit do not emit
together.

**Solved on cases.** The
[tests](../tests/operators/test_floor_rate_pushes.py) hold each, on the
torus of 6 by 6 equal units at `kappa = 0.1` unless stated.

- *The two edges.* Solved from the state of rest as one: 0.75 below,
  the gate, and 1.1113 above in the rate of the unit, where the rhythm
  of the medium stands at 1.1078, the reciprocal of the hold edge of a
  unit opened by one.
- *Between the edges, with supplied rates.* A unit at 0.8 of the rate
  of the others emits with them, and they keep their rhythm. With a
  unit at 1.05 the whole medium emits as one at 1.048.
- *Beyond an edge, with supplied rates.* A unit at 0.7, and one at 1.3,
  is let go: it emits at its own rate within 0.02 while the others stay
  within 0.01 of theirs, and its pairs carry what they differ.
- *Whole turns on the pairs.* A unit at 0.7 emits once less than each
  neighbour: its rate takes four steps back and each neighbour gives
  one. At 0.5 it takes two turns, at 1.4 one the other way, and at 2.0
  two. The steps add up to nothing, and the last pair is crossed within
  20 periods. A unit at 0.8 moves no step.
- *A change of clock.* With every rate doubled the same emissions,
  steps and turns are found, at twice the rhythm and in as many
  periods, with supplied rates and on the pairs.
- *A settled torus,* under the slow marker: the torus with four places
  of [Proposition 52](FLOOR_WINDINGS.md#floor-rule-windings), with the
  unit that emits alone sped by eight steps. The exchange takes the
  push back within one turn of steps, the steps of every rate are the
  turns around its unit, and the cut changes.

<a id="floor-rule-pushes-seen"></a>
## Seen before the reading of the pushes

**A first look.** Thirty pushes of five settled runs of the pilot
torus, and the torus of equal units at `kappa` of 0.05, 0.1 and 0.3
with 21 ratios under each law, were read before anything was derived.
They showed a slower unit held down to the hold edge and let go below
it with supplied rates, a medium that follows a faster unit, and on the
pairs a unit that misses one emission and takes four steps back.

**A pilot.** With the module of the reading: the torus of equal units
at `kappa` of 0.05, 0.1 and 0.3, 168 cases, and the 36 settled runs of
the torus from the seeds 0 and 1, which no declared table uses, 576
pushes.

- *The edges.* With supplied rates the unit is held in each of the 24
  cases between the two solved edges and let go in each of the 60
  beyond them, down to three hundredths on either side of an edge.
  Beyond the lower edge it emits at its own rate, within four
  thousandths. Beyond the upper one it emits up to a hundredth above
  its own rate, and the others up to five thousandths above theirs.
- *On the pairs.* The 24 pushes between the edges carry no turn. Of
  the 60 beyond an edge, 47 carry whole turns between their two
  bounds, one to three of them, and 12 carry none where the least
  bound is none: the unit is held apart at a lag or a lead. One push
  carries none where both bounds are one: the unit stays apart with
  refusals. After the turns the medium is at one rhythm again, and the
  last pair is crossed two to 82 periods after the push.
- *The steps and the turns.* In all 660 cases on the pairs the steps of
  every rate are the turns around its unit within the bound of its
  four pairs, and they add up to nothing.
- *The settled runs.* A push of one step moves no step and carries no
  turn in 86 cases of 144, and one of two steps in 55 of 144. Of the
  288 pushes of four or eight steps, 255 are given back within three
  steps and 287 within four, one turn of steps. The slack of the
  reading was set at one turn after this was seen. The cut is kept in
  37 of those 288, and 267 come to rest. The last pair is crossed 13
  periods after the push at the median.

<a id="floor-rule-pushes-reading"></a>
## The reading of the pushes, declared before any run

**The table.** Two parts, 1,224 cases.

- *The torus of equal units.* At `kappa` of 0.025, 0.075, 0.15, 0.2
  and 0.25, none of which was read, with shares of 1 and 0.1. The torus
  is brought to emit as one, and the rate of one unit is pushed to 14
  ratios: 0.94, 0.97, 1.03 and 1.06 of each of the two edges solved at
  that conductance, and 0.4, 0.5, 0.6, 2, 2.5 and 3. Under supplied
  rates and under the exchange on the pairs: 280 cases, each followed
  while its slowest unit emits 300 times.
- *The settled runs.* The 59 settled runs of the torus that the
  [reading of the moves](FLOOR_WINDINGS.md#floor-rule-moves-outcome)
  stored, under the exchange on the pairs. In each, the rate of the
  first unit of its first part, and of its last part, is pushed by one,
  two, four and eight steps up and down: 944 pushes, each followed
  until the medium rests, as the pushes of that reading.

**What is read.** The emissions of the pushed unit against those of
each of its neighbours, the turns that go around every unit, the steps
that every rate takes, the rhythm of the unit and of a far one over
their last 40 emissions, the parts at the end and the periods to the
last crossing of a pair.

| Regularity | Criterion |
| --- | --- |
| R1. The two edges | With supplied rates, in every case of the torus of equal units, the unit is held when its ratio lies between the two solved edges and let go when it does not. |
| R2. Nothing between them | On the pairs, every push between the two edges leaves the unit held. |
| R3. Whole turns | On the pairs, nine pushes in ten beyond an edge, or more, carry a whole number of turns around the unit, the same on its four pairs, between the two bounds of that push. |
| R4. Steps and turns | On the pairs, in every case, the steps that the rate of every unit takes are the turns that go around it, within `2 S + 1` for each of its four pairs, and the steps of all add up to nothing. |
| R5. Given back | Of the pushes of four or eight steps of a settled run, nine in ten or more are given back within four steps: the rate of the unit takes that many steps against the push. |

Recorded with no criterion: for each conductance and law, the cases
held beyond an edge and let go between the edges; the turns found
against their bounds; for the settled runs and each size of push, the
steps given back, the pushes that move no step and carry no turn, those
that keep the cut and those that come to rest; and the periods to the
last crossing.

**How the reading is decided.** The
[program](RESEARCH_PROGRAM.md#research-current-question) names three
outcomes. R1 decides the edge: if it holds, the least push that sets a
turn going with supplied rates is a ratio that is told beforehand, the
first outcome for the edge. R3 and R5 decide the count: if both hold,
the turns that a push carries follow the push within one turn, the
first outcome for the count. If R3 or R5 fails, the count depends on
the state of the medium and is no function of the push, the second
outcome. R2 and R4 check the proposition, and a failure of either
names a statement that does not hold on the model. The third outcome
holds if the steps and the turns cannot be read after a push that
changes the cut, which R4 tells.

**Stated before the runs.**

- R1 is expected to hold in every case, and R2 and R4 too.
- R3 is expected to hold, with a few pushes held apart beyond an edge
  where the least bound is none, and at most a few that carry fewer
  turns than their least bound.
- R5 is expected to hold, with nearly every large push given back
  within four steps and about nine in ten within three.
- A push of one step is expected to move no step in about six cases in
  ten, and a push of eight steps in none. The cut is expected to be
  kept in about one large push in eight.
- Not known: whether the edges solved at `kappa = 0.025`, where both
  lie within a tenth of one, tell the cases three hundredths from
  them; whether a push carries more than four turns; what the settled
  runs with many parts give back.

**The duration.** Measured before launching, on the pilot: 292 seconds
for 744 cases with eleven workers. The table of 1,224 cases is
estimated at seven to ten minutes with eleven workers.

<a id="floor-rule-pushes-outcome"></a>
## The outcome of the reading of the pushes

The 1,224 cases were run and read once, on 2026-12-08, in 7 minutes 51
seconds with eleven workers. None broke, and each of the 280 cases of
the torus of equal units emits as one before its push.

| Regularity | Outcome |
| --- | --- |
| R1. The two edges | 140 cases of 140. Holds. |
| R2. Nothing between them | 40 of 40. Holds. |
| R3. Whole turns | 98 of the 100 pushes beyond an edge. Holds. |
| R4. Steps and turns | 1,084 cases of 1,084. Holds. |
| R5. Given back | 469 of the 472 pushes of four or eight steps. Holds. |

**The first outcome holds, for the edge and for the count.** With
supplied rates the least push that sets a turn going is an edge that
is solved beforehand: at five conductances that had not been read, the
unit is held three hundredths inside each edge and let go three
hundredths outside it, in every case. With the exchange on the pairs a
push beyond an edge is answered by whole turns, between two bounds
that the push fixes, and a settled torus gives a push of four steps or
more back within one turn of steps. Both read ratios of rates alone.

**Recorded.**

- *The edges.* They stand at 0.902 and 1.027 of the rate of the others
  at `kappa = 0.025`, at 0.755 and 1.083 at 0.075, and at 0.75 below
  with 1.169, 1.228 and 1.289 above at 0.15, 0.2 and 0.25. With
  supplied rates no unit is held beyond an edge and none is let go
  between them. A unit that is let go emits at its own rate, up to
  twelve thousandths above it, and the others up to five thousandths
  above theirs. A medium that follows a faster unit emits at 0.985 to 1
  of the rate of that unit.
- *The turns on the pairs.* Of the 100 pushes beyond an edge, 20 carry
  no turn, the unit being held apart from the others, 30 carry one
  turn, 26 two, 22 three and two four. 78 stand at their least bound
  and 64 at their most. In 98 the medium is at one rhythm again at the
  end, and the last pair is crossed two to 134 periods after the push.
  The two pushes outside their bounds, at 0.2 and 0.25, carry none
  where both bounds are one, and their unit stays apart at a rhythm of
  its own.
- *The settled runs.* Of the 944 pushes 900 come to rest. The table
  gives them by the steps of the push, 118 pushes for each.

| Steps of the push | -8 | -4 | -2 | -1 | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Move no step and carry no turn | 0 | 9 | 57 | 85 | 50 | 22 | 3 | 0 |
| Steps given back, at the median | 8 | 4 | 0 | 0 | 0 | 0 | 3 | 7 |
| Given back within four steps | 117 | 118 | 118 | 118 | 118 | 116 | 118 | 116 |
| Keep the cut | 25 | 37 | 58 | 79 | 52 | 15 | 10 | 4 |
| Come to rest | 111 | 111 | 115 | 116 | 118 | 112 | 111 | 106 |

- *Where the steps go.* After a push of eight steps the unit has given
  7.2 of them back at the mean. Each of its four neighbours holds 0.72
  of a step of the push, each unit two away 0.24, and the units
  farther away 0.08 to 0.14 each.
- *The time.* The last pair is crossed 15 periods after the push at
  the median, within 88 in nine cases in ten, and after 3,195 at the
  most.

**Against what was stated before the runs.**

- R1, R2 and R4 hold in every case, as expected.
- R3 holds, as expected: 18 pushes are held apart where the least
  bound is none, and two carry fewer turns than their least bound.
- R5 holds, as expected: 469 of 472 large pushes are given back within
  four steps, and 421 within three, nine in ten.
- A push of one step moves no step in 135 cases of 236, about six in
  ten as expected, and one of eight steps in none. The cut is kept in
  76 of the 472 large pushes, one in six against one in eight.
- What was not known. The edges solved at `kappa = 0.025` tell the
  cases three hundredths from them. No push carries more than four
  turns. The settled runs with many parts are read below.

**Read after the runs.** None of this was declared. The counts come
from a script written before the runs were read.

- *A unit that emits alone, and one of a part.* A push of one step
  down moves no step in 81 of the 103 cases of a unit of a part of
  several, and in four of the 15 of a unit that emits alone. One step
  up moves none in 48 of 103 and in two of 15. A part holds its unit
  against a small push, more against one that slows it than against
  one that speeds it.
- *The rhythm of the medium.* After a push of eight steps up the
  medium that rests emits at 1.028 of its rhythm before, at the median,
  and up to 1.12. After eight steps down it emits at 0.9985, and at
  0.966 at the least. A medium follows a unit that is sped and carries
  one that is slowed.
- *The two shares.* On the torus of equal units the turns found are
  spread alike at the two shares of a step: 28, 17, 12, 12 and one case
  of none to four turns at a share of a tenth, and 32, 13, 14, 10 and
  one at a share of one.
- *The range given back.* Of the eight steps of a push the unit gives
  back two at the least and twelve at the most, and of four steps none
  to eight.

**Counted later.** From the stored runs, with a script written after
the outcome above was read, and not declared. Of the 100 pushes beyond
an edge the two bounds differ in 54: 34 carry the least number of
turns and 20 the most. Of the 50 pairs of cases beyond an edge that
differ only by the share of a step, 44 carry the same number of turns
and six carry one more at the share of a tenth.

**What this decides.** A medium answers a push on the rate of one of
its units in two ways, and both are counted. It holds the unit up to
an edge: a set carries a slower unit and follows a faster one, and
nothing is carried. Beyond the edge a turn is set going around the
unit. With supplied rates it goes on without end, at the difference of
the two rhythms, which in every case read is larger than the distance
of the edge from one. With the exchange on the pairs it goes around a whole number
of times, each taking four steps of the push back, until the medium is
at one rhythm again, with the steps of the push spread over its units.

How the answer depends on the rhythm. It does not, beyond the clock.
The edges are ratios, a push is counted in steps and its answer in
turns, and with every rate doubled the same emissions follow at twice
the rhythm. The least change of a rate that lets a unit go is a share
of that rate: a quarter where the gate holds the unit, and less where
the wave does at a low conductance.

What the answer is not. It is no delay and no weight: the turns follow
the emissions as they come, and the time that an answer takes, 15
periods at the median, is that of the medium coming to rest. And the
count is told only between two bounds: which of the two a push meets is
not derived.

What stays supplied. The push, the medium, the start, and the reading
of the exchange with its rise: the size of a turn of steps is the rise
to the number of pairs of the unit.

What the outcome hands on. To resistance (E7): an edge that is a share
of the rate, and a count of turns that follows the push within one
turn. To rates (E1): what the exchange on the pairs does with a rate
that is pushed, a spread of its steps over the medium at the pace of
the turns. To statistics (E9): one prepared medium and one push that
meet one bound or the other, which is a case of outcomes that the push
does not fix. To scale (E8): the same question for a part pushed as
one.

Limits. One torus of 36 units. The edges are solved for one unit of
another rate in a medium of equal units that emits as one, and the
settled runs in several parts are read against the push only. A push
falls just after an emission of the medium. Pushes of eight steps at
the most, and ratios of 0.4 to 3.

<a id="floor-rule-pushes-engine"></a>
## Three units on a path in the research law

`run_floor_resonance` executes the exchange with the registered
Expansion, Coherence and Silence, under the live grammar
([rates](FLOOR_RATES.md#floor-rule-rates-engine)). A
[test](../tests/operators/test_floor_rate_exchange_engine.py) prepares
three units of equal forms on a path, the middle one at 0.7 of the rate
of the others, with the exchange on the pairs at `kappa = 0.3`. Over
ten periods the middle unit emits once less than each of its two
neighbours. Its rate ends two steps up, one for each of its pairs, that
of each neighbour one step down, and the three then emit as one.

Limits. Three units and two pairs, which lie on no face: the test
holds the fourth statement of [Proposition 56](#floor-rule-pushes) for
one turn, and no edge. No torus was run in the research law.
