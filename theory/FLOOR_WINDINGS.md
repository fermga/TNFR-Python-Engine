# The windings of the floor rule set

This chapter belongs to the [floor rule set](FLOOR_EMISSION_ORGANIZATION.md),
whose [ledger](EMERGENCE_LEDGER.md) tracks its stages. The set is not
canonical, and neither is any rule stated here. Each statement is marked
as proved, as solved or observed on a model at stated parameters, or as
open.

A [settled medium](FLOOR_TIME.md#floor-rule-time) gives every part a
phase, its lag, and it [holds its state](FLOOR_TIME.md#floor-rule-passage-outcome)
against a small difference. This chapter asks whether the lags hold a
whole number: the turns that they make around a cycle of the medium. It
derives what such a winding is and what it needs, reads the settled
rings at hand, and declares a reading of pushes of a stated size and of
a torus, with its [outcome](#floor-rule-windings-outcome). It then asks
what the [places that wind](#floor-rule-moves) do while a medium comes
to rest after a push, derives how a turn is carried, and declares a
reading of pushes followed in their stages, with its
[outcome](#floor-rule-moves-outcome). Last it asks what a
[medium that does not settle](#floor-rule-cycles) holds, derives what
one rhythm and a long cycle allow, and declares a reading of such
media, with its [outcome](#floor-rule-cycles-outcome). The three
answer to obligation E6 of the
[generative chain](EMERGENT_ONTOLOGY.md#generative-chain), and the
last to E3 as well. The
[tests](../tests/operators/test_floor_windings.py) use
[exact models](../tests/operators/_floor_windings.py), and no engine
code runs in them.

<a id="floor-rule-windings"></a>
## The winding of a settled medium

**Definitions.** In a settled medium the *lag* of a unit is the share of
the period from the emission of a chosen unit to its own. Along a pair
of the medium the *step* from one unit to the other is the difference of
their lags, taken between minus a half and a half: the shorter way
around the period. The *winding* of a cycle of the medium is the sum of
the steps around it. A *boundary* of a cycle is one of its pairs whose
two units belong to two parts. On a lattice a *face* is the cycle of the
four units around a square.

**Proposition 52 (the windings of a settled medium).**

1. *A whole number.* The winding of a cycle is a whole number, defined
   wherever no two neighbours of the cycle stand half a period apart. It
   changes its sign with the sense in which the cycle is followed. A
   pair inside a part adds nothing to it, and a cycle whose units belong
   to one part or to two has no winding.
2. *The turns of the emission.* The winding counts the turns that the
   instants of emission make around the period while the cycle is
   followed once. A ring whose parts emit one after the other around
   it, each less than half a period after the one before, has the
   winding one, with the sense in which the emission travels.
3. *What a winding needs.* A cycle that winds crosses three boundaries
   or more. If it crosses three, two of them or more hold no relation.
   If it crosses four, one or more holds none. It can wind with a
   relation on every boundary only if it crosses five or more. A face
   that winds therefore has a pair that holds no relation.
4. *Held with the state.* A winding changes only when two neighbours of
   its cycle pass half a period apart. A state that is held therefore
   keeps the winding of every cycle. The law sets nothing at half a
   period: two units that far apart hold no relation and exchange as
   any other pair does.
5. *Around a place.* On a lattice the windings of the faces inside a
   region add up to the winding of its border. A face that winds is
   then a place: every cycle that goes once around it, and around no
   other face that winds, winds as it does. On a torus the windings of
   the faces between two neighbouring rows add up to the difference of
   the windings of the two rows, and likewise for two columns. Those of
   all the faces add up to zero, so the faces that wind come in pairs
   of opposite sense.

*Proof.* (1) The steps around a cycle add up to the difference of a lag
with itself, which is a whole number of periods, and a step is defined
unless its two lags stand half a period apart. Followed the other way,
every step changes its sign. Two units of one part have one lag. Around
a cycle through two parts the steps are one number as often as its
opposite. (2) A step is the share of the period from the emission of
one unit to the nearest emission of the next, before it or after it.
(3) Every step is under a half, so two of them do not add up to one. By
the fourth statement of [Proposition 50](FLOOR_TIME.md#floor-rule-time)
the step of a pair that holds a relation is under a quarter. A winding
of one over `m` boundaries of which `u` hold no relation is then under
`u / 2 + (m - u) / 4`, which gives `u > 4 - m`. (4) The winding is a
whole number, and it follows the lags without a jump while no step is
half a period. In a state that is held a small difference dies, so the
lags come back. A pair half a period apart holds no relation by that
fourth statement, and the exchange reads only which unit emits. (5) A
pair inside the region lies on two of its faces, which follow it in
opposite senses, so its two steps cancel while no pair stands half a
period apart. A torus has no border.

**What the proposition leaves open.** Which windings a medium comes to:
the start decides, as it decides the cut. Whether a push of a stated
size undoes one. And whether a face that winds can move, since a
settled medium repeats itself in every period.

**Solved on cases.** The [tests](../tests/operators/test_floor_windings.py)
hold each, on states solved from a cut, an order of emission and rates
with the [law of a settled medium](FLOOR_TIME.md#floor-rule-time).

- *A ring that winds.* The ring of 24 units at `kappa = 0.1`, in five
  parts of eight, one, eight, five and two units. Its lags make one
  turn, through five boundaries of which three hold no relation. With
  the forms of its first part pushed by a tenth of their height above
  the sink, the exact model keeps the cut and the turn. Pushed by four
  tenths it comes to rest in two parts, which hold no turn.
- *A torus with places that wind.* The torus of 6 by 6 units at
  `kappa = 0.1`, in four parts of one, two, 16 and 17 units. Four faces
  wind, two in each sense, around the two smallest parts. Each of them
  meets three parts with no relation between them. No row and no column
  winds, the sums of the fifth statement hold, and a small difference
  is multiplied by 0.82 in a period.

<a id="floor-rule-windings-seen"></a>
## Seen before the declared reading

Three things were read before the reading below was declared.

**The stored lags of the settled rings.** The
[reading of the lags](FLOOR_TIME.md#floor-rule-time-outcome) stored the
lag of every unit of its 148 settled runs of the two rings. They were
read to choose this question and again to prepare it.

- 109 runs have no winding and 39 have one turn, two of them in the
  other sense.
- No run in two parts winds, as the first statement gives: 74 runs. On
  the ring of 12 units 19 of the 30 runs in three parts wind and 6 of
  the 17 in four. On the ring of 24 units 2 of the 5 runs in five parts
  wind, the 2 in six, in the other sense, and the 10 in seven, and none
  of the 3 in eight.
- With drawn rates 33 runs of 97 wind, and with stepped rates 6 of 51.
- The largest step of a run reaches 0.497 of a period, and 50 runs hold
  a step above 0.45.
- Of the 45 groups of settled starts that share a cut, 44 share their
  winding. In one, three starts hold one turn and a fourth none, with
  two neighbouring units one step of their rates apart.

**A pilot on a torus.** Sixteen runs of eight cells of a torus of 6 by
6 units, from the seeds 0 and 1, which the declared reading does not
use. Eleven are settled, one is moving and four emit as one.

- Five of the 11 settled runs hold faces that wind: two, two, two, four
  and six, as many in one sense as in the other. Four of the five hold
  rows or columns that wind. With stepped rates the torus ends in two
  parts or in one.
- Each settled run solves the law of a settled medium within `2e-12` of
  the level, its relations hold the lag within `2e-11` of `kappa`, and
  a small difference is multiplied by 0.75 to 0.94 in a period.

**A pilot of pushes.** On six settled rings from the seeds 0 and 1, one
of which winds, and on the 11 settled runs of the torus above, the
forms of each part were pushed toward the sink.

- At a tenth of their height the cut is kept in 15 pushes of 18 on the
  rings and in 32 of 37 on the torus. The windings of a state that
  winds are kept in 4 pushes of 5 on the ring and in 19 of 22 on the
  torus.
- At four tenths the cut is kept in 7 pushes of 18 and in 10 of 37, the
  windings of a state that winds in none of 5 and in 4 of 22, and one
  push makes a turn in a ring that had none.
- In each of the 75 pushes that keep the cut, the windings are kept.

<a id="floor-rule-windings-reading"></a>
## The reading, declared before any run

**The table.** Two parts.

- *The settled rings.* The 148 settled runs of the two rings, each
  prepared in the state that the reading of the lags stored. Each of
  their 477 parts is pushed by a tenth, by a quarter and by four tenths
  of the height of its forms above the sink: 1,431 pushes.
- *The torus.* The torus of 6 by 6 units, with `kappa` of 0.1 and 0.3,
  shares of 1 and 0.1 and the six kinds of rates of the grids, from the
  seeds 2, 3 and 4: 72 runs, each through the twelve windows of the
  grids and their stretch of 300 events for each unit. Each part of a
  settled run is pushed by a tenth and by four tenths.

**What is read.** A push lowers the forms of one part just after it has
emitted. The medium is then followed over 400 cycles at a time, up to
four times, until its parts emit in turn with intervals within `1e-6`
of one period, and its cut and its windings are read. On the rings the
winding is that of the ring. On the torus the windings are those of its
six rows, its six columns and its 36 faces. A settled run of the torus
is also set against the law of a settled medium, and a small difference
is carried through it as in the
[reading of the passages](FLOOR_TIME.md#floor-rule-passage-reading).

| Regularity | Criterion |
| --- | --- |
| W1. A place that winds | Some settled run of the torus holds a face that winds. |
| W2. In pairs | In every settled run of the torus the windings of the faces between two neighbouring rows, and between two neighbouring columns, add up to the difference of the windings of the two, and those of all the faces to zero. |
| W3. What a winding needs | Every ring, row, column and face that winds crosses three boundaries or more, with two or more pairs that hold no relation when it crosses three, and one or more when it crosses four. |
| W4. Held | In every settled run of the torus a small difference shrinks over a period. |

Recorded with no criterion: the runs of the torus that are settled,
moving or emit as one; the settled runs with a face, a row or a column
that winds and the number of their faces that wind; the misses of the
law and of the relations on the torus and the factor of a small
difference; and for each size of push, on the rings and on the torus,
the pushes after which the medium comes to rest, those that keep the
cut, those that keep the windings, those of a state that winds that
keep them, and those that make a winding in a state that had none.

**How the reading is decided.** W2 and W3 check the proposition on the
declared runs: if either fails, a statement of it does not hold on the
model, and it is named. If W4 fails in a run, the windings of that run
are not held, which is the third outcome of the
[program](RESEARCH_PROGRAM.md#research-current-question) for it. If W4
holds, W1 decides: the first outcome holds if a settled run of the
torus holds a face that winds, and the second if none does. The pushes
say against which size of difference a winding is kept. They are
reported with the outcome and do not change it.

**Stated before the runs.**

- W1 is expected to hold: about four settled runs of the torus in ten
  with drawn rates are expected to hold faces that wind, and none with
  stepped rates.
- W2 and W3 are expected to hold in every case, and W4 in every settled
  run.
- About two runs of the torus in three are expected to be settled, and
  those with stepped rates at `kappa = 0.3` to emit as one.
- A push of a tenth is expected to keep the windings of a state that
  winds in eight to nine cases in ten, and a push of four tenths in
  about one in five. Wherever a push keeps the cut it is expected to
  keep the windings.
- Not known: how many of the 39 rings that wind keep their turn at each
  size; whether a push of a tenth makes a winding; the most faces that
  wind in one run; whether a run of the torus at `kappa = 0.1` is
  moving.

**The duration.** Measured before launching, on the runs of the pilots
with eight workers: 93 to 97 seconds for a run of the torus and 5 to 30
for what is read of it, and 4 to 60 seconds for a settled ring with its
pushes. The table is estimated at 20 to 25 minutes with eleven workers.

<a id="floor-rule-windings-outcome"></a>
## The outcome of the reading

The 148 settled rings and the 72 runs of the torus were read once, in
the night of 2026-12-07 to 2026-12-08, in 23 minutes with eleven
workers. None broke. Of the runs of the torus 59 are settled, seven are
moving and six emit as one.

| Regularity | Outcome |
| --- | --- |
| W1. A place that winds | 31 of the 59 settled runs of the torus hold a face that winds. Holds. |
| W2. In pairs | 59 runs of 59. Holds. |
| W3. What a winding needs | The 251 windings of the rings and of the torus. Holds. |
| W4. Held | 59 runs of 59. Holds: a small difference is multiplied by 0.71 to 0.98 in a period. |

**The first outcome holds.** A settled medium holds whole numbers, the
windings of its lags, and on the torus a winding stands around a place:
a face where three parts or more meet. The places come in pairs of
opposite sense, and the state that holds them is held.

**Recorded.**

- *The faces that wind.* Of the 59 settled runs of the torus 28 hold
  none, ten hold two, 11 hold four, six hold six, three hold eight and
  one holds 12: 136 faces in all. 29 runs hold a row or a column that
  winds.
- *The law on the torus.* Each of the 59 settled runs solves the law of
  a settled medium within `2e-11` of the level, and its relations hold
  the lag within `3e-11` of `kappa`. A small difference is multiplied
  by 0.86 in a period, in the median.
- *The pushes.* The table gives, for each size, the pushes that keep
  the cut, those that keep the windings, those of a state that winds
  that keep them, and those of a state that does not wind that make a
  winding.

| Medium and push | Pushes | Keep the cut | Keep the windings | Of a state that winds, keep them | Of one that does not, make one |
| --- | --- | --- | --- | --- | --- |
| Rings, a tenth | 477 | 441 | 466 | 162 of 173 | 0 of 304 |
| Rings, a quarter | 477 | 353 | 447 | 146 of 173 | 3 of 304 |
| Rings, four tenths | 477 | 218 | 382 | 99 of 173 | 21 of 304 |
| Torus, a tenth | 276 | 228 | 243 of the 273 read | 169 of 198 | 1 of 75 |
| Torus, four tenths | 276 | 103 | 143 of the 266 read | 76 of 194 | 5 of 72 |

  In each of the 1,343 pushes that keep the cut, the windings are kept.
  On the torus three pushes of a tenth and ten of four tenths have not
  come to rest after 1,600 cycles.

**Against what was stated before the runs.**

- W1 holds, as expected. Faces that wind were expected in about four
  settled runs in ten with drawn rates and in none with stepped rates.
  They are found in 28 of 40 with drawn rates and in 3 of 19 with
  stepped ones: both parts of that statement failed.
- W2, W3 and W4 hold in every case, as expected.
- About two runs of the torus in three were expected to be settled, and
  59 of 72 are. Those with stepped rates at `kappa = 0.3` were expected
  to emit as one: four of twelve do, seven are settled and one is
  moving. That part failed.
- A push of a tenth was expected to keep the windings of a state that
  winds in eight to nine cases in ten. It does in 162 of 173 on the
  rings, 94 in a hundred, and in 169 of 198 on the torus, 85. A push of
  four tenths was expected to keep them in about one case in five: it
  does in 99 of 173 and in 76 of 194. That part failed.
- Wherever a push keeps the cut it keeps the windings, as expected.
- What was not known. A push of a tenth makes a winding once, on the
  torus, and never on the rings. The most faces that wind in one run
  are 12. No run of the torus at `kappa = 0.1` is moving.

**Read after the runs.** None of this was declared. The tables by
parameter come from a script written before the runs were read.

- *The torus by parameter.* At `kappa = 0.1` the 36 runs are settled
  and 25 hold faces that wind, 116 faces in all. At 0.3, 23 are
  settled, seven moving and six as one, and six hold 20 faces. With
  drawn rates 40 runs of 48 are settled and 28 hold faces that wind.
  With stepped rates 19 of 24 are settled and three do, all with the
  wider step. The two shares give 15 runs of 26 and 16 of 33.
- *What carries a winding.* Of the 212 windings of the torus 171 cross
  three boundaries, with two pairs that hold no relation in 78 and
  three in 93. The 39 turns of the rings cross three to seven
  boundaries. No winding found has fewer than two pairs with no
  relation.
- *The rings that wind.* Of the 39, 34 keep their turn whichever part
  is pushed by a tenth, 20 by a quarter and six by four tenths. Five
  lose it whichever part is pushed by four tenths. Where a ring loses
  its turn it ends in fewer parts, in 106 pushes of 112.
- *Windings that a push makes.* On the rings 24 pushes make a turn,
  three of a quarter and 21 of four tenths. They start from two to
  five parts and end in three or four.

**What this decides.** A settled medium holds whole numbers: the turns
of its lags around the cycles of its medium. On a torus they stand
around places, the faces where three parts or more meet, in pairs of
opposite sense. Every winding found goes through two pairs or more
that hold no relation. A winding is held as the state is: a small
difference dies, and a push keeps it whenever it keeps the cut. A push
of a tenth of the forms of one part keeps it in 85 to 94 cases in a
hundred.

What these places are not. They do not move: a settled medium repeats
itself in every period. They are alike only in their whole number, one
turn in one sense or the other. Nothing was read of how two of them act
on each other, or of what a place does while a medium comes to rest.

What stays supplied. The medium: its cycles and its faces are those of
the supplied pairs. And the start, which decides whether a medium
winds and where: 31 settled runs of the torus in 59, and 39 rings in
148.

What the outcome hands on. To objects (E6): organizations with a whole
number that the law holds, around places of a medium of two
dimensions, which neither move nor are shown to act on each other. To
resistance (E7): nothing yet, since nothing moves. To identity (E2): a
whole number for each cycle, beside the cut and the place of the
rates. To nearness (E4): a face that winds is where three parts meet
on the supplied lattice.

Limits. One torus of 36 units, 72 runs from three starts, and the
settled rings of one reading. A push lowers the forms of one part,
after its emission, and the windings are read once the medium has come
to rest. The research law ran three units on a triangle and no torus.

<a id="floor-rule-windings-engine"></a>
## Three units that hold a turn in the research law

`run_floor_resonance` executes the exchange with the registered
Expansion, Coherence and Silence, under the live grammar
([rates](FLOOR_RATES.md#floor-rule-rates-engine)). The
[tests](../tests/operators/test_floor_rate_exchange_engine.py) prepare
three units of one rate on a triangle, a third of a period apart, on the
turn of units alone that
[Proposition 50](FLOOR_TIME.md#floor-rule-time) gives. The first has
just emitted. The next one to emit has seen the two others emit since
its own emission, and the last one has seen one.

The law emits nine times in the order of that turn. The lags of the
three make one turn around the triangle, in the sense in which they
were prepared, and in the other sense when the two last units change
places: the start decides the sense. The first five emissions come at
the instants of the turn within `1e-6`. The law starts with no memory,
and in its second period, while a unit still holds the period that it
has alone, the write gives one pair a relation of three hundredths of
its full conductance, which falls at the next write of that pair. The
later instants move by less than three thousandths of a gap.

The same test reads the stages of the three units, the time since the
last emission of each over its last interval, at the four instants at
which every unit holds an interval. They make the same turn as the
lags, in the same sense, as the first statement of
[Proposition 53](#floor-rule-moves) gives for a medium at rest.

Limits. Three units and nine emissions, prepared on the turn. No ring
in parts and no torus was run in the research law, and no carry.

<a id="floor-rule-moves"></a>
## The places that wind on the way to rest

A settled torus holds places that wind, and they do not move while the
medium repeats itself. This part asks what they do while a medium comes
to rest after a push: whether a place moves from face to face, whether
two of opposite sense meet and cancel, and how far one travels. It
answers to obligation E6. The
[tests](../tests/operators/test_floor_winding_moves.py) use
[exact models](../tests/operators/_floor_winding_moves.py), and no
engine code runs in them.

**Definitions.** The [stage](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-stage)
of a unit is the time since its last emission over the period that its
memory holds, and its [count clock](FLOOR_TIME.md#floor-rule-time) is
the count of its emissions plus its stage. Along a pair the *step of
the stages* is the difference of the two count clocks less the nearest
whole number, and the *winding of the stages* around a cycle is the sum
of its steps. A pair *crosses* when that difference passes a whole
number and a half: its two units stand half a turn apart. Two pairs
that cross at one time and lie on one face follow each other, and a
*chain* is a set of pairs that cross at one time and follow each other
from face to face. A *carry* is what a chain does to the windings. A
*place* is a face that winds, followed from where it begins to where
it ends.

**Proposition 53 (the moves of the places that wind).** On a medium of
which every pair lies on two faces that follow it in opposite senses,
as a torus is:

1. *A whole number at every instant.* The winding of the stages around
   a cycle is a whole number at every instant at which no two
   neighbours of the cycle stand half a turn apart. In a settled medium
   it is the winding of the lags.
2. *One turn across a pair.* The windings change only at a crossing. A
   crossing of one pair takes one turn from one of its two faces and
   gives it to the other, and no other face changes. The windings of
   all the faces of a torus add up to zero at every instant.
3. *One turn at most, where three stages meet.* A face of four units
   holds one turn at most, in one sense or the other. A face whose
   units hold one stage or two does not wind. Around a face that winds
   no half turn holds every stage.
4. *Carried along a boundary.* Units that hold one stage and one period
   cross their neighbours of another stage and period together, on
   every pair between the two sets. A face that meets only those two
   stages passes from the first set to the second as often as back,
   and keeps its winding. A chain therefore changes the winding only
   at its *ends*, faces where a third stage is met: as many gain a turn
   as lose one. A chain that does not fork has two ends or none, and it
   forks only at a face whose units hold the two stages in turn.
5. *Made, undone or moved.* A chain with two ends carries one turn from
   one to the other. If neither end winds, it makes two places of
   opposite sense, one at each end. If both wind, it undoes them. If
   one winds, that place moves to the other end: a *hop*. In each case
   the two ends stand as far apart as that boundary runs, and not only
   side by side.
6. *When a pair can cross.* Between two instants the count clocks run
   at the paces of the periods that the units hold, and a pair crosses
   only if its two units hold two periods. At an instant the count
   clock of a unit that emits goes to its next count, by one less its
   stage, and that of a unit that keeps its own period is read on its
   new one. In a settled medium every unit holds the period of the
   medium and emits at the stage one, so no pair crosses and no place
   moves.

*Proof.* (1) The differences of the count clocks around a cycle add up
to nothing, and each step is its difference less a whole number, which
is defined unless the difference is a whole number and a half. In a
settled medium the count clocks of two units differ by a whole number
plus their lag, by the third statement of
[Proposition 50](FLOOR_TIME.md#floor-rule-time). (2) While no pair
crosses, every whole number stays, and so does every winding. At a
crossing the whole number of one pair moves by one. The pair lies on
two faces that follow it in opposite senses, so one sum loses a turn
and the other gains it. Over all the faces every pair is counted once
in each sense. (3) Four steps under a half add up to less than two.
Units of one stage have no step between them, and around a face of two
stages a step comes as often as its opposite. A sum of one turn needs
every step under a half while the stages go once around the circle.
(4) The count clocks of the units of such a set differ by whole
numbers and run at one pace, so their differences with the units of
the other set pass a whole number and a half at one time. Around a
face, a step from the first set to the second loses a turn at that
time and a step back gains one. A face that meets nothing else passes
one way as often as the other. Every pair of the chain gives one turn
and takes one, so the faces that gain are as many as those that lose.
A face of four units holds three pairs of one chain or more only if
its units hold the two stages in turn. (5) The windings of the two
ends move by one, in opposite senses, and by the third statement each
is minus one, zero or one before and after. (6) The difference of two
count clocks that run at one pace does not change. In a settled medium
the count clock of every unit advances by one in each period at a
constant pace, by that third statement.

**How an instant is read.** At an instant the count clocks jump. The
jump of a unit that emits is read as its passage to its next count,
and that of a unit that keeps its own period as the passage from its
stage on the old period to its stage on the new one. The crossings of
one instant are read in the order in which those passages meet them.
The windings after the instant do not depend on that reading. The two
ends that a carry joins can depend on it when one instant holds
several chains.

**What the proposition leaves open.** Whether a push brings two
neighbours through half a turn at all, which of the three things its
carries do, and whether a place that lasts through the way to rest
ends on another face.

**Solved on cases.** The
[tests](../tests/operators/test_floor_winding_moves.py) hold each.

- *One unit.* On a torus of 6 by 6 units, a unit passes half a turn
  from three neighbours of one stage. The chain of those three pairs
  runs around it, and makes two places of opposite sense on the two
  faces of its fourth pair, side by side. On its way back the two are
  undone.
- *Three units of one stage in a row,* between two units of another.
  Their pairs with the row above cross together, and so do those with
  the row below. Each chain makes two places of opposite sense three
  faces apart, where the three stages meet, and the faces between them
  do not wind. One of the three then goes back alone, and the place at
  its end hops by one face.
- *Any passage.* Count clocks drawn anew thirty times, from three
  seeds: the windings that the carries give are those read anew after
  every draw, they add up to zero and no face holds two turns.
- *The settled torus with four places* of
  [Proposition 52](#floor-rule-windings). Its stages wind as its lags.
  With no push nothing is carried in twenty periods. With the unit
  that emits alone pushed by a tenth, two of the four places are undone
  between two instants, 1.46 periods after the push, and two are made
  on the same faces 0.46 periods later, when that unit emits. The
  medium rests with the windings of the start, which are those of its
  lags. Pushed by four tenths, the cut changes, the four places are
  undone, and of the places made on the way one hops two faces. With
  another part pushed by a tenth, nothing is carried.

<a id="floor-rule-moves-seen"></a>
## Seen before the reading of the moves

**A pilot.** The 11 settled runs of the pilot on the torus
[above](#floor-rule-windings-seen), from the seeds 0 and 1, which the
declared reading does not use. Each of their 37 parts was pushed by a
tenth and by four tenths and followed carry by carry: 74 pushes.

- 70 pushes come to rest. In all 74 the windings that the carries give
  are those read anew at every instant, in the 70 they are those of
  the lags at rest, and no chain forks.
- A push of a tenth holds a carry in 14 cases of the 36 that come to
  rest, and 11 of the 14 rest with the windings of the start: places
  are undone and made again. A push of four tenths holds a carry in 23
  cases of 34.
- Those 37 pushes hold 239 carries: 82 hops, 69 makings and 88
  undoings, 125 between two instants and 114 at one. A hop is found
  in 17 of the 37.
- The two ends of a carry stand one to five faces apart. Of the 82
  hops, 40 join faces two apart or more, and so do 20 of the 69
  makings and 36 of the 88 undoings.
- In the 70 pushes that come to rest, of the 144 places that stand
  before the push 89 are undone and 55 rest. Of those 55, 54 rest on
  the face where they stood: nine left
  it on the way, up to four faces, and eight came back. 51 places made
  on the way rest, 45 of them where they were made.
- The last carry falls 1.9 periods after a push of a tenth, at the
  median, and 11 periods after one of four tenths, with 105 at the
  most. A medium is read at rest after 400 periods or more.
- Three of the four pushes that do not come to rest hold carries, 34
  in all, and every place made there is undone.

**A first reading that was wrong.** A first follower read the
crossings of one time one by one, in the order of the pairs. It counted
thousands of places made and undone at once, since every pair between
two sets of one stage crosses at the same time. Read chain by chain,
as the fourth statement requires, the same pushes hold the 239 carries
above. Nothing of the first count is used.

<a id="floor-rule-moves-reading"></a>
## The reading of the moves, declared before any run

**The table.** The 72 runs of the torus of the
[reading above](#floor-rule-windings-reading): `kappa` of 0.1 and 0.3,
shares of 1 and 0.1, the six kinds of rates of the grids and the seeds
2, 3 and 4. That reading stored their windings and not their states,
so the runs are made again, and their states are stored this time.
Each part of a settled run is pushed by a tenth and by four tenths of
the height of its forms above the sink, just after it has emitted.

**What is read.** The medium is followed over 400 cycles at a time, up
to four times, until its parts emit in turn with intervals within
`1e-6` of one period. At every instant the count clocks are read, the
pairs that crossed since the last instant are gathered in chains, and
each carry is counted by what it does, by whether it falls between two
instants or at one, and by the faces between its two ends, the shorter
way around the torus. Every place is followed from the face where it
stands or is made to the face where it rests or is undone.

| Regularity | Criterion |
| --- | --- |
| M1. Followed | In every push, at every instant, the windings that the carries give from the start are those read anew on the count clocks. |
| M2. The lags at rest | In every push that comes to rest and whose lags tell the winding of every face, the windings followed are those of the lags. |
| M3. Places hop | Of the pushes that come to rest and hold a carry, one in four or more holds a hop. |
| M4. Along a boundary | Of the hops of the pushes that come to rest, one in four or more joins two faces that stand two apart or more. |
| M5. Displaced | Of the places that stand before a push and rest after it, one in ten or more rests on another face. |

Recorded with no criterion: the runs that are settled, moving or emit
as one; the pushes that come to rest, with their cut and their
windings kept or not; the pushes with a chain of more than two ends;
for each size of push, the carries by what they do, by when they fall
and by the faces between their ends, the places by how they begin and
end, the pairs undone by how their two places began, the faces between
the start and the rest of a place and the farthest that it stood, the
periods to the last carry and the periods that a place made on the way
lasts; and the same for the pushes that do not come to rest.

**How the reading is decided.** The
[program](RESEARCH_PROGRAM.md#research-current-question) names three
outcomes. If M1 or M2 fails, the winding of the stages cannot be
followed through the way to rest: the third. If both hold and M3
fails, places are made and undone and none travels: the second. If M1,
M2, M3 and M5 hold, places move and one that lasts ends elsewhere: the
first. The pilot makes a fourth case likely, which the program did not
name: M1, M2 and M3 hold and M5 fails. Places then hop on the way and
are made and undone in pairs, and a place that lasts rests where it
stood. It is declared here as its own case, between the first and the
second. M4 says how a place moves and does not change the case.

**Stated before the runs.**

- Known beforehand. The reading above followed the same pushes to
  their end: 276 parts, of which 273 come to rest after a tenth and
  266 after four tenths, with the cut kept in 228 and 103 and the
  windings in 243 and 143. What is new is the way between. The runs
  are expected to be those of that reading: 59 settled, 7 moving and 6
  that emit as one.
- M1 and M2 are expected to hold in every case.
- M3 is expected to hold, with a hop in a third to two thirds of the
  pushes that carry. M4 is expected to hold, with about half the hops
  two faces apart or more.
- M5 is expected to fail, with under one place in ten on another
  face.
- About four pushes of a tenth in ten and seven of four tenths in ten
  are expected to hold a carry, and most pushes of a tenth that carry
  to rest with the windings of the start.
- The last carry is expected within a few periods of a push of a tenth
  and within some tens of one of four tenths.
- Not known: whether a chain forks in some push; the longest hop;
  whether any place that stands is displaced; what the pushes that do
  not come to rest carry.

**The duration.** Measured before launching, on the runs of the
pilots: 67 to 97 seconds for a run of the torus, and 0.1 to 8 seconds
for a push that is followed, 205 seconds for the 74. The table is
estimated at 13 to 17 minutes with eleven workers.

<a id="floor-rule-moves-outcome"></a>
## The outcome of the reading of the moves

The 72 runs were made and read once, on 2026-12-08, in 17 minutes with
eleven workers. None broke. 59 are settled, seven are moving and six
emit as one, and their 276 parts give 552 pushes, of which 536 come to
rest: 271 of a tenth and 265 of four tenths.

| Regularity | Outcome |
| --- | --- |
| M1. Followed | 552 pushes of 552. Holds. |
| M2. The lags at rest | 536 pushes of 536, with no face left untold. Holds. |
| M3. Places hop | 265 of the 386 pushes that come to rest and hold a carry. Holds. |
| M4. Along a boundary | 666 of the 1,592 hops. Holds. |
| M5. Displaced | 51 of the 1,160 places that stand before a push and rest after it. Fails. |

**The fourth case holds, the one declared between the first and the
second outcome.** The winding of the stages is followed through the
whole way to rest. On that way places hop, along a boundary between
two parts and not only to the next face, and pairs of opposite sense
are made and undone. A place that lasts through the way rests on the
face where it stood, in 1,109 cases of 1,160.

**Recorded.** No chain has more than two ends in any push.

| Pushes that come to rest | A tenth | Four tenths |
| --- | --- | --- |
| Pushes | 271 | 265 |
| Keep the cut | 226 | 103 |
| Keep the windings | 241 | 142 |
| Hold a carry | 176 | 210 |
| Hold a carry and keep the windings | 146 | 87 |
| Carries | 1,080 | 2,966 |
| Hops, between two instants and at one | 227 and 178 | 668 and 519 |
| Makings, between two instants and at one | 133 and 193 | 501 and 349 |
| Undoings, between two instants and at one | 225 and 124 | 436 and 493 |
| Hops whose ends stand two faces apart or more | 184 of 405 | 482 of 1,187 |
| Makings whose ends do | 178 of 326 | 340 of 850 |
| Undoings whose ends do | 188 of 349 | 388 of 929 |
| Places that stand before the push: undone, rest | 278, 744 | 590, 416 |
| Of those that rest, on another face | 12 | 39 |
| Of those that rest, that left their face on the way | 77 | 71 |
| Places made on the way: undone, rest | 420, 232 | 1,268, 432 |
| Of those that rest, away from where they were made | 32 | 128 |
| Pairs undone: two that stood, one that stood and one made, two made | 123, 32, 194 | 234, 122, 573 |
| Of the pairs of two made, made together | 156 | 418 |
| Periods to the last carry: median, most | 3.0, 172 | 15, 190 |
| Periods that a place made and undone lasts: median, most | 0.75, 117 | 0.48, 158 |

The two ends of a carry stand up to five faces apart, and one place
rests six faces from where it stood, the farthest that the torus has.
Sixteen pushes have not come to rest when the following ends, and 12 of
them hold carries: 1,672 makings, 1,690 undoings and 32 hops. All but 13 of those
makings are side by side, and a place made there lasts 0.26 periods at
the median and 2.2 at the most.

**Against what was stated before the runs.**

- The runs are those of the reading above, as expected: 59 settled,
  seven moving and six as one.
- M1 and M2 hold in every case, as expected.
- M3 holds, as expected. A hop was expected in a third to two thirds
  of the pushes that carry, and it is found in 69 in a hundred: above
  that range.
- M4 holds, as expected, with 42 hops in a hundred two faces apart or
  more, against about half.
- M5 fails, as expected: 4.4 places in a hundred rest on another face.
- A carry was expected in about four pushes of a tenth in ten. It is
  found in 176 of 271, 65 in a hundred: that part failed. In four
  tenths it was expected in seven of ten, and is found in 210 of 265.
  Most pushes of a tenth that carry rest with the windings of the
  start, as expected: 146 of 176.
- The last carry falls three periods after a push of a tenth, at the
  median, and 15 after one of four tenths, as expected. In some pushes
  it falls far later, up to 172 and 190 periods.
- What was not known. No chain forks. The longest hop joins faces five
  apart. 51 places that stand are displaced. The pushes that do not
  come to rest make and undo places side by side, within a period.
- 273 and 266 pushes were stated to come to rest, and 271 and 265 do.
  The cause is read below.

**Read after the runs.** None of this was declared. The counts come
from a script written before the runs were read, changed afterwards
only to group the displaced places.

- *Against the stored reading.* The 72 runs made again have the kinds
  of those of the reading above, and the 59 settled ones its windings
  face by face. Each of the 536 pushes that come to rest keeps or
  changes its cut and its windings as it did there. That reading
  counted a push at rest when its parts emit in turn after 1,600
  cycles. Three such pushes are not within `1e-6` of one period and
  are not counted here. None of the three holds a carry.
- *The cut and the carries.* Each of the 329 pushes that keep the cut
  keeps the windings, and 204 of them hold carries on the way: 136 of
  226 at a tenth and 68 of 103 at four tenths. Of the 207 pushes that
  change the cut, 182 hold carries and 54 rest with the windings of
  the start.
- *States that wind.* A push of a tenth holds a carry in 162 of the
  198 that come to rest from a state that winds, and in 14 of the 73
  from a state that does not. A push of four tenths does in 191 of 194
  and in 19 of 71.
- *The places displaced.* Of the 51, 49 follow a push that changes the
  cut. The other two rest on a face that held a place of the same
  sense, in a medium that keeps its cut and every winding: the windings
  are those of the start, and the following has given two places each
  other's face. 28 of the 51 rest one face away, five two, 14 three,
  two four, one five and one six, in 35 pushes.
- *Places that do not last.* Of the 1,688 places made and undone in
  the pushes that come to rest, 1,019 last less than a period.

**What this decides.** The places that wind can be followed through
the way of a medium to rest, turn by turn. Their moves are those of the
cut. A turn is carried along the boundary between two parts when the
two pass half a turn apart, so a place hops between two faces where
three parts meet, up to five faces at once, and two places are made or
undone that far apart. A place that lasts comes back: after a push
that keeps the cut the medium rests with the cut and the windings of
the start, whatever was carried on the way. Where the
cut changes, the places of the start are mostly undone and others
made. At the median the last carry falls three periods after a push
of a tenth and 15 after one of four tenths, long before the medium is
read at rest.

What these places are not. None travels in a medium at rest, and none
keeps moving after a push. A place stands where three parts meet, and
it moves only when a boundary between parts does. No speed of a place
was read, and nothing was read of how two places act on each other
beyond the pairs that a chain makes or undoes.

What stays supplied. The medium and its faces, the start, which
decides the cut, and the push: its part and its size.

What the outcome hands on. To objects (E6): organizations that are
discrete, alike in their whole number and held with the state, whose
moves are those of the cut and end when the medium rests. To
resistance (E7): nothing yet, since nothing keeps moving. To identity
(E2): a place stands where three parts meet, and the following can
give two places each other's face while every winding stays, so a
place has no identity beyond its face and its sense. To time (E3):
the pushes that do not come to rest make and undo places within a
period, which is all that was read of a medium that does not settle.

Limits. One torus of 36 units and the 59 settled runs of one reading.
A push lowers the forms of one part just after its emission. The
stage is the one that the memory of the law gives, and a jump of the
count clocks at an instant is read by the stated passage, on which the
two ends that a carry joins can depend. The windings at each instant do
not. The research law ran the stages of three units on a triangle, and
no carry.

<a id="floor-rule-cycles"></a>
## The places of a medium that does not settle

A place that winds moves with the cut, and it rests where it stood once
the medium rests. Some media do not come to rest: the intervals of a
unit differ from one emission to the next. This part asks whether such
a medium holds places that last and keep moving, at a pace that can be
read, or only makes and undoes places where its parts cross. It answers
to obligation E6, and to E3 for what such a medium keeps. The
[tests](../tests/operators/test_floor_long_cycles.py) use
[exact models](../tests/operators/_floor_long_cycles.py), and no engine
code runs in them.

**Definitions.** A medium has *one rhythm* on a stretch when the counts
of the emissions of every two of its units stay within a bounded
difference there, as in the third statement of
[Proposition 49](FLOOR_RATES.md#floor-rule-rates). Write `B` for the
largest range of such a difference and `S` for the largest stage at
which a unit stands. A medium *repeats itself after a long cycle* when
its emitters and its gaps come back after a stretch, with its rates,
its relations and the memory of its units. The *length* of the cycle is
the number of emissions of a unit in it. A settled medium repeats
itself after a long cycle of length one.

**Proposition 54 (what a medium that does not settle carries).**

1. *No turn keeps going.* In a medium of one rhythm the difference of
   the count clocks of two units stays within a range of `B + 2 S`.
   Over any stretch a pair therefore carries at most `B + 2 S + 1`
   turns more in one sense than in the other. No place keeps crossing
   the pairs around a part, or around the torus, in one sense, unless a
   place of the other sense crosses them after it.
2. *One count in a long cycle.* In a connected medium that repeats
   itself after a long cycle, every unit emits the same number of times
   in it.
3. *Every place comes back.* Over a long cycle of length `k` the count
   clock of every unit advances by `k`, so every difference of two
   count clocks comes back. Every pair is crossed as often in one sense
   as in the other, and every winding is the one before the cycle.
   Whatever is carried within the cycle is carried back within it: a
   place is undone and made again, two are made and undone, or one hops
   and comes back, at the pace of the cycle. No place travels.
4. *What a carry within a cycle needs.* A pair crosses within a long
   cycle only if the difference of the count clocks of its two units
   passes a whole number and a half within it. In a settled medium that
   difference does not change. It changes where the intervals of a unit
   differ within the cycle, and where a unit keeps its own period,
   whose count clock jumps at its emission.
5. *A time over long cycles.* In a medium that repeats itself after a
   long cycle of length `k`, the count of the long cycles is a time for
   every unit: each reads one of them in `k` of its emissions, and at
   the same place of two long cycles the count clocks of two units
   differ by the same number.

*Proof.* (1) The difference of two count clocks is the difference of
two counts plus that of two stages, and a stage lies between zero and
`S`. The whole number nearest a difference moves by no more than the
difference does, plus one. A place of one sense that crosses a pair one
way is a crossing of one sign, and a place of the other sense that
crosses it the same way is a crossing of the other sign, by the second
statement of [Proposition 53](#floor-rule-moves). (2) The rates come
back. By the second statement of Proposition 49 the logarithm of the
rate of a unit moves over the cycle by `ln g` times the sum, over its
pairs, of the emissions of the other unit less its own. That sum is
the Laplacian of the medium applied to the counts of the cycle. It
vanishes at every unit, so on a connected medium the counts are equal.
(3) The count of every unit advances by `k`, by the second statement,
and its stage comes back with its memory. The whole number of every
pair then comes back, and the windings with it, by the second
statement of Proposition 53. (4) A pair crosses when that difference
passes a whole number and a half, and the sixth statement of
Proposition 53 gives when it can change. (5) By the second and third
statements.

**What the proposition leaves open.** Whether a medium that does not
settle repeats itself after a long cycle, and of which length. Whether
anything is carried within it. And what a medium does that never
repeats itself: the first statement bounds what a pair carries there,
and says nothing of a pace.

**Solved on cases.** The
[tests](../tests/operators/test_floor_long_cycles.py) hold each.

- *Counts within a bound.* Count clocks drawn anew two hundred times on
  a torus of 6 by 6 units, with counts within two and stages under one
  and a half. Every pair is crossed more than fifty times, and none
  carries more than six turns in one sense over the other.
- *The settled torus with four places* of
  [Proposition 52](#floor-rule-windings) is a long cycle of four
  instants and of length one. Nothing is carried, and the four places
  stand.
- *A long cycle of length two.* The torus at `kappa = 0.3`, settled in
  three parts of five, five and 26 units, with the forms of its second
  part pushed by four tenths. After a hundred cycles it repeats itself
  every five instants, in three parts of one, ten and 25 units. Every
  unit emits twice in the cycle, at two intervals that differ by 0.89
  of their mean. One unit refuses the period once in each cycle and
  keeps its own, and the largest stage at which a unit emits is 1.48.
  The count clock of every unit advances by two over the cycle. No
  face winds, and nothing is carried.
- *A pair that is made and undone in every long cycle,* under the slow
  marker. A run of the torus with stepped rates at `kappa = 0.3`
  repeats itself every five instants, with two emissions of every unit.
  In each cycle two places of opposite sense are made side by side at
  one instant and undone at another, half a period later. One pair is
  crossed once each way in every cycle and carries no turn.
- *A place that goes to the next face and back,* under the slow marker.
  The torus at `kappa = 0.1`, settled in eight parts, with one part
  pushed by a tenth and left for 1,600 cycles. The intervals of a unit
  differ by a thousandth, no unit refuses the period, and no long cycle
  is found. Eight places stand through 240 periods. One of them goes to
  the next face for five periods and a half and comes back, twice, 112
  periods apart.

<a id="floor-rule-cycles-seen"></a>
## Seen before the reading of the long cycles

**What the reading of the moves had counted.** Its 16 pushes that do
not come to rest hold 3,394 carries up to the end of their following,
nearly all of them places made and undone side by side within a
period, and 12 of the 16 hold one. Nothing was read there of the seven
moving runs.

**A pilot.** The 24 cells of that reading from the seeds 0 and 1, which
no declared table uses: 48 runs, of which 36 are settled, seven are
moving and five emit as one. Of the 344 pushes of the settled ones,
nine do not come to rest. Those 16 media were followed while every unit
emits 2,400 times.

- All 16 are followed with no miss. No pair carries a turn more in one
  sense than in the other over the stretch, while in five media some
  pair is crossed 2,400 times.
- 14 repeat themselves after a long cycle of three to ten instants: 13
  of length two and one of length three. In each of the 14 every unit
  emits as often, and every winding is back after the cycle.
- In 13 of those 14 some unit keeps its own period, and in 12 the two
  intervals of a unit differ by 0.83 to 1.07 of their mean. One medium
  of length two has no such unit, and its intervals differ by 0.04.
- 13 of the 14 hold no face that winds. One holds the pair that is
  made and undone in every long cycle.
- Two media show no long cycle. Their intervals differ by 0.001 and by
  0.034 of their mean, and no unit keeps its own period. They hold
  eight and 12 places through the stretch. In one a place goes to the
  next face and back every 112.2 periods, 5.5 periods away each time.
  In the other two places do, every 145.5 periods, 38.4 away. The gaps
  of the first come nearest to themselves after 786 periods, within
  `5e-7` of a period.
- In all 16 the windings of the second half of the stretch are those
  of the first. The three media that carry hold as many carries in
  each half: 28 and 28, 34 and 34, 1,200 and 1,200.

**A first stretch that was too short.** The same media were first
followed over 240 emissions, a third of which is shorter than the pace
of the two media with no long cycle. The reading follows 2,400.

<a id="floor-rule-cycles-reading"></a>
## The reading of the long cycles, declared before any run

**The table.** The media that do not settle of the
[reading of the moves](#floor-rule-moves-outcome): its seven moving
runs of the torus, each made again through the windows of the grids,
and its 16 pushes that do not come to rest, each prepared again from
the settled state that the reading stored, pushed and left for the
1,600 cycles of that reading. That is 23 media.

**What is read.** Each medium is followed in its stages while every
unit emits 2,400 times. A long cycle is looked for from the first third
of the stretch on, up to a third of it: the least number of instants
after which the emitters repeat and every gap comes back within `1e-9`
of a period. Read with it: the emissions of each unit in the cycle, the
windings at its two ends, and the turns that each pair carries over it.
Over the whole stretch: the carries, the turns that each pair carries
in one sense over the other, the range of the counts and the largest
stage, the windings after every instant, and the stays of the medium
away from the windings that it holds most often.

| Regularity | Criterion |
| --- | --- |
| L1. Followed | In every medium, at every instant, the windings that the carries give are those read anew on the count clocks. |
| L2. No turn keeps going | In every medium no pair carries, over the stretch, more than `B + 2 S + 1` turns in one sense over the other, with `B` and `S` read on that medium. |
| L3. A long cycle comes back | In every medium with a long cycle every unit emits as often in it, the windings at its two ends are the same, and no pair carries a turn over it. |
| L4. Nothing new | In every medium the windings found after the instants of the second half of the stretch were found in the first. |
| L5. A pace | In every medium that carries, the two halves of the stretch hold as many carries, within a fifth and one. |

Recorded with no criterion: the media by the length of their long
cycle or with none; those with units that keep their own period, with a
face that winds and with a carry, in a long cycle or with none; the
carries by what they do and by the faces between their ends; the most
crossings of one pair; the places by how they begin and end; and for
each medium that carries, the periods from one stay away to the next
and the periods that a stay lasts.

**How the reading is decided.** The
[program](RESEARCH_PROGRAM.md#research-current-question) names three
outcomes. If L1 fails, the stages of a medium that does not settle
cannot be followed: the third. If L2 fails, some pair carries turns in
one sense without the bound of the first statement, and a turn keeps
going: the first. L2 and L3 check the proposition, and a failure of
either names a statement that does not hold on the model. If L1 and L2
hold, four cases are told apart. No medium carries: nothing moves in a
medium that does not settle either. Some media carry and L5 fails:
places are made and undone with no pace, the second outcome. L4 fails:
windings appear that were not there, and a place may be travelling,
which is then read further. Some media carry and L4 and L5 hold: places
are made and undone, or go to another face and come back, at a pace
that can be read, and none travels. The pilot makes this last case
likely. The program did not name it, and it is declared here between
the first and the second outcome.

**Stated before the runs.**

- L1, L2 and L3 are expected to hold in every case, and L4 and L5 too.
- About nine media in ten are expected to repeat themselves after a
  long cycle, most of length two, and nearly all of those to hold a
  unit that keeps its own period.
- About one medium in five is expected to carry. A medium that carries
  in a long cycle is expected to make and undo a pair once in it. One
  that carries with no long cycle is expected to send a place to the
  next face and back at a pace of a hundred periods or more.
- Most of the 12 pushes that carried in the reading of the moves are
  expected to carry nothing here, since their last carry fell ten
  periods after the push at the median.
- Not known: whether a medium carries with no pace; whether a long
  cycle is longer than three emissions; whether a place stays away
  longer than it stays; whether a place hops more than one face.

**The duration.** Measured before launching, on the 16 media of the
pilot: 118 seconds with eleven workers, a run taking 50 seconds for its
windows and up to 70 for its stretch. The table of 23 media is
estimated at two to four minutes with eleven workers.

<a id="floor-rule-cycles-outcome"></a>
## The outcome of the reading of the long cycles

The 23 media were followed and read once, on 2026-12-08, in 113 seconds
with eleven workers. None broke.

| Regularity | Outcome |
| --- | --- |
| L1. Followed | 23 media of 23. Holds. |
| L2. No turn keeps going | 23 of 23. Holds: no pair of any medium carries a turn over the stretch, and one pair is crossed 4,800 times. |
| L3. A long cycle comes back | Each of the 23 media repeats itself after a long cycle, and holds the criterion. Holds. |
| L4. Nothing new | 23 of 23. Holds. |
| L5. A pace | The four media that carry. Holds. |

**The last case holds, the one declared between the first and the
second outcome.** Four media make and undo places at a pace that can
be read, that of their long cycle, and no place travels. The other 19
carry nothing. In this reading no place goes to another face: every
carry makes or undoes two places side by side.

**Recorded.**

- *The long cycles.* 22 media have a long cycle of length two, of three
  to nine instants, and one of length six, of 21 instants. The gaps
  come back within `5e-12` of a period.
- *Units that keep their own period.* Every medium has a unit that
  emits alone. In 20 media one to four units keep their own period,
  and the intervals of a unit differ by 0.59 to 1.25 of their mean.
  The three with no such unit have length two and intervals that
  differ by 0.003, 0.003 and 0.019.
- *One rhythm.* The counts of two units stay within one in 16 media
  and within two in seven, and a unit stands at a stage of 1.62 at the
  most.
- *The 19 media that carry nothing* hold no face that winds. In nine of
  them some pair is crossed in every period, by chains that carry
  nothing.
- *The four media that carry,* by what a long cycle holds: four
  makings and four undoings in a run in parts of one, two and 33
  units; three and three in a run in parts of one, nine and 26; one
  and one after a push that ends in parts of one, one, three, 14 and
  17; three and three in the cycle of length six, after a push that
  ends in parts of one, one, 12 and 22. The third of these also holds
  two places that stand through the stretch.

**Against what was stated before the runs.**

- L1 to L5 hold, as expected.
- Nine media in ten were expected to repeat themselves after a long
  cycle, and all 23 do, 22 of them with length two. A unit that keeps
  its own period is found in 20 of the 23.
- One medium in five was expected to carry, and four of 23 do. A
  medium that carries in a long cycle was expected to make and undo
  one pair in it. One of the four does, and the others three or four:
  that part failed.
- A medium that carries with no long cycle was expected to send a
  place to the next face and back. No medium of the table is without a
  long cycle, so nothing was read of it.
- Most of the pushes that carried in the reading of the moves were
  expected to carry nothing: 14 of the 16 pushes do not.
- What was not known. No medium carries without a pace. One long cycle
  is longer than three emissions. In one medium a pair is on its faces
  for more of the cycle than it is away. No place hops.

**Read after the runs.** None of this was declared.

- *Pairs of no duration.* The four media that carry were followed again
  over 240 emissions. In the two runs three of the four pairs of a
  cycle, and one of the three, are made and undone within one instant.
  The windings before and after that instant are the same, so such a
  pair is found only in [how an instant is read](#floor-rule-moves).
  The pairs that last do so for 0.39 of a period, one in a cycle; for
  0.02 and 0.04, two in a cycle; for 1.63 periods of the two of a
  cycle, one; and for half a period, three in the cycle of length six.
- *Where they stand.* In each of the four media the pairs that last
  stand on two faces beside a unit that emits alone and keeps its own
  period.
- *Where the table has no medium.* All 23 media are at `kappa = 0.3`.
  The two media of the pilot with no long cycle are at 0.1, where no
  declared run of the torus is moving and no declared push fails to
  come to rest.
- *A converse of the first statement,* derived after the reading and
  held by a [test](../tests/operators/test_floor_long_cycles.py). Where
  two units hold two rhythms, their count clocks drift apart by the
  difference of the two in each unit of time, and their pair carries
  that many turns in one sense over the other, by the sixth statement
  of [Proposition 53](#floor-rule-moves). Where no count clock falls
  back every crossing goes that way, and
  [Proposition 55](FLOOR_CURRENTS.md#floor-rule-currents) counts what a
  pair carries where one does. A turn therefore keeps going exactly
  where two rhythms meet. On the torus, one unit of period 0.8
  among units of period one is crossed five times in five beats on
  each of its pairs, in one sense. Among units of one stage the chain
  closes around it and nothing is carried. With a unit of a third
  stage beside it, a turn goes around it once in each beat: two places
  are made on the two faces of that pair and undone when the unit
  crosses its third neighbour. Under the exchange on the pairs no
  medium that was read holds two rhythms.

**What this decides.** On this torus, under the exchange on the pairs,
a medium that does not settle is a medium that settles over a long
cycle: its emitters and its gaps come back after two emissions of
every unit, in 22 cases of 23, and in 20 a unit refuses the period
and keeps its own. The count of its long cycles is a time. It holds no place that travels. What four such media hold is a
pair of places made and undone beside such a unit, once or a few times
in each long cycle: a pace, and no motion. The first statement gives
the reason. Under one rhythm the count clocks of two units stay within
a bound, and no turn keeps going.

What stays supplied. The medium, the start and the push, as before,
and the reading of the exchange: on the pairs it gives a medium one
rhythm, and neither that reading nor the rise is derived.

What the outcome hands on. To objects (E6): under one rhythm nothing
keeps moving, by a proof for a place alone and in every medium that
was read. A turn keeps going where two rhythms meet, which the
exchange on the pairs leaves nowhere. To time (E3): the media that do
not settle that were read have a time, the count of their long cycles.
To rates (E1): the two readings of the exchange part here. One rhythm
goes with places that rest, and several rhythms with turns that keep
going where they meet. To resistance (E7): nothing yet.

Limits. One torus of 36 units and 23 media, all at `kappa = 0.3`,
followed over 2,400 emissions, with a long cycle looked for up to a
third of that. Two media of the pilot show no long cycle and hold a
place that goes to the next face and back, and nothing of that kind is
in the table. The moving runs of the rings and of the other media of
the [reading of the lags](FLOOR_TIME.md#floor-rule-time-outcome) were
not read for a long cycle. An instant is read by the stated passage.
No long cycle was run in the research law, and no medium of two
rhythms was run on the torus.
