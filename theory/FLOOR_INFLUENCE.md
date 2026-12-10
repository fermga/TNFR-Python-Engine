# What bounds an influence in the floor rule set

This chapter belongs to the [floor rule set](FLOOR_EMISSION_ORGANIZATION.md),
whose [ledger](EMERGENCE_LEDGER.md) tracks its stages. The set is not
canonical, and neither is any rule stated here. Each statement is marked
as proved, as solved or observed on a model at stated parameters, or as
open.

The [passage of a difference](FLOOR_TIME.md#floor-rule-passage) found two
ways in which one part of a settled medium learns of another: at once
through a relation, and at an emission, a quarter of a period later or
more, where two parts hold none. The distance of a medium is the supplied
one, [where every pair can relate](FLOOR_NEARNESS.md#floor-rule-nearness-outcome)
and under [every write that reads circles](FLOOR_PROPORTIONS.md#floor-rule-proportions-outcome).
This chapter asks how far a difference gets in a period, in the steps of
a medium and in the parts that it crosses, and whether a rate bounds it.
It derives what an emission passes on to a unit that holds no relation,
which is an average with weights that the rise fixes, what the flow
passes through a relation, and what a medium keeps of a difference in the
end. It declares a reading of the settled runs of a torus, with its
[outcome](#floor-rule-influence-outcome). It answers to obligation E5 of
the [generative chain](EMERGENT_ONTOLOGY.md#generative-chain). The
[tests](../tests/operators/test_floor_influence.py) use
[exact models](../tests/operators/_floor_influence.py), and no engine
code runs in them. The research law
[executes the average](#floor-rule-influence-engine) on three units.

<a id="floor-rule-influence"></a>
## What an emission passes on

**Where a bound is asked.** The founding document sets no rate inside a
resonant structure. It holds that two nodes of one structure transform
together, and puts that in the place of a transmission from one to the
other ([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-bound-on-an-influence)).
The chain asks for a largest rate between organizations. On 2026-12-09
the owner asked that the options most coherent with the structure and the
dynamics of the paradigm be adopted. Under that delegation this line adds
no delay to a relation. What the law does inside a set of related parts
is derived as it stands, and a bound is asked between such sets.

**Definitions.** Take a medium under the law with the
[exchange](FLOOR_RATES.md#floor-rule-rates) on its pairs, and a second run
of it that is close and makes the same emissions in the same order. The
*move* of an emission is its instant in the second run less its instant
in the first. A unit *holds no relation* when the relation of each of its
pairs is zero. The *pending move* of such a unit is the move that its
next emission would have if none of its pairs emitted before it. A
*lowering* of a unit lowers its form by a small share of its height above
the sink, which makes a unit alone emit sooner by that share of its
period. Moves are counted in periods of the medium over that share. In a
settled medium that [holds its state](FLOOR_TIME.md#floor-rule-passage),
the *common move* of a lowering is the one move with which every emission
ends.

**Proposition 60 (what an emission passes on).** Write `g` for the rise.

1. *An average.* A unit that holds no relation emits when its own time
   since its last emission makes one turn. At an emission of `p` of its
   pairs its pending move takes the share `1 - g ** -p` of what separates
   it from the move of that emission, and its own emission has the move
   that is then pending. So when `d` of its pairs emit, one at a time,
   between two of its emissions, the move of the second is

   `g ** -d * m + sum over k of (g - 1) * g ** (k - 1 - d) * m_k`,

   with `m` the move of the first and `m_k` the move of the `k`-th of
   those emissions. The weights are positive and add up to one. The last
   pair to emit weighs `1 - 1/g`, 0.074, and each earlier one less by
   `1/g`. The rule holds for a move of any size while the order of the
   emissions stays.
2. *Where no unit holds a relation.* No move is larger than the largest
   pending move of the start, or smaller than the least: an influence
   does not grow. A move passes at an emission, to the units that have a
   pair with the emitter and to no other. In a settled medium two such
   units emit a quarter of a period apart or more, so a difference
   advances by four steps of the medium in a period at the most, and what
   first arrives after `k` steps along one way is at most
   `(1 - 1/g) ** k` of it. On a connected medium every move tends to one
   amount, a mean of the pending moves of the start with positive
   weights: such a medium holds its state against a difference of its
   instants.
3. *A ring that emits in turn.* Take a ring whose units hold no relation,
   each emitting after one of its two pairs and before the other. A wave
   of moves that turns by `q` from a unit to the next is multiplied in
   each period by
   `(g ** -2 + (g - 1) g ** -2 e ** (i q)) / (1 - (1 - 1/g) e ** (-i q))`,
   whose modulus is less than one unless `q` is zero. A difference is
   carried, in the sense in which the emissions go around, by
   `(g - 1) ** 2 / g` steps in a period, 0.0059, and its variance grows by
   `(g - 1) (g + g ** -2)` steps squared in a period, 0.154. It spreads
   over `D` steps in about `D ** 2 / 0.154` periods, and no rate carries
   it.
4. *Through a relation.* Between two instants the flow passes a
   difference of the form of a unit to every unit of its related set,
   after any time. After a time `t` with no emission the form of a unit
   `k` relations away differs by at most
   `(c t) ** k / k! * e ** ((c - m) t)` of that difference. Here `c` is
   the largest rate of a unit times the conductances of its relations,
   and `m` the least rate of a unit times its whole conductance.
5. *A part moves as one.* The units that a wave opens emit at the instant
   of the unit at its level. The emissions of the units of a part have
   one move, whatever the steps of the medium between them, so no count
   of steps bounds an influence inside a part.
6. *The end.* In a settled medium that holds its state every emission
   ends with one common move. The medium keeps the size of a difference
   and not its place.
7. *What bounds an influence.* A difference leaves a related set only at
   one of its emissions, and at that instant it reaches every set that
   has a pair with the emitter. In a period it crosses at most as many
   boundaries between related sets as the medium has instants, and one
   boundary at the least along every way. Where no two parts hold a
   relation the fourth statement of
   [Proposition 51](FLOOR_TIME.md#floor-rule-passage) gives four
   boundaries in a period at the most. Inside a related set the fourth
   and the fifth statements above give no least time.

*Proof.* (1) A unit with no relation has in its own time the form row of
a unit alone, by the second statement of
[Proposition 50](FLOOR_TIME.md#floor-rule-time), and its level reads its
form only, so it emits each time its own time has advanced by one turn.
Its rate is its rate after its last emission times `g` to the number of
its pairs that have emitted since, the fifth statement of that
proposition. Write `r` for its rate and `u` for its pending move: its own
time in the second run is less by `r u`. An emission of `p` of its pairs
that comes later by `delta` leaves the unit at the rate `r` for that long
in place of `g ** p r`, so its own time is then less by
`r u + (g ** p - 1) r delta`, which at the rate `g ** p r` is the pending
move `g ** -p u + (1 - g ** -p) delta`. At its own emission the unit
starts a turn later by its move, at one rate in both runs, and that move
stays pending. As many steps of one pair give the weights. The own time
between two emissions is linear in the instants of the emissions, so the
rule reads no size of a move. (2) An average lies between the least and
the largest of what it averages. The rule reads the moves of the pairs of
a unit and no other, and by the fourth statement of Proposition 50 a pair
that holds no relation in a settled medium has its units a quarter of a
period apart or more. Each step multiplies a move by `1 - 1/g` at the
most. Over a period every unit emits once, so the moves pending after a
period are those pending before it, taken through one step for each
instant. Each step has rows that add up to one and a positive diagonal,
and the steps join the pairs of the medium, so on a connected medium the
steps of a period make a primitive matrix, whose powers tend to one row
of positive weights. (3) A unit reads its own last move with the weight
`g ** -2`, the move that the unit after it made in the round before with
`(g - 1) g ** -2`, and the move that the unit before it has just made with
`1 - 1/g`. A wave gives the factor. Its numerator has the squared modulus
`g ** -2 - 2 (g - 1) g ** -4 (1 - cos q)` and its denominator
`g ** -2 + 2 (1 - 1/g) (1 - cos q)`. Near `q = 0` the logarithm of the
factor is `-i v q - s q ** 2 / 2` with `v` the drift and `s` the growth
of the variance. (4) The heights of the forms follow `dh / dt = (N - D) h`
between two instants, with `D` the diagonal of the rates times the whole
conductances and `N` the rates times the relations, which has no negative
entry. The flow is the sum, over the counts `j`, of the products of `j`
factors `N` between flows of `D` alone, whose entries are at most
`e ** (-m t)` in all. A product of fewer than `k` factors has no entry
between two units `k` relations apart, and the entries of `N ** j` are at
most `c ** j`. (5) The rise of a unit lowers the outflow of the units
related to it under their level by a margin that is not zero, and a close
run opens the same units at the instant of the unit at its level. (6) A
difference of the state, with every event read at its own instant, dies
there. The two runs then hold one state at every event, and by the first
statement of Proposition 50 they differ by one shift of every instant.
(7) By the third statement of Proposition 51 only the exchange acts
outside the related set of an emitter, at the instant of its emission, on
every unit that has a pair with it. Every part emits once in a period.

**What the proposition leaves open.** How fast the bulk of a difference
arrives where parts hold relations. Which units hold the common move of a
medium. Whether a settled medium holds its state is proved where no unit
holds a relation, on any connected medium, which extends the sixth
statement of Proposition 51 from complete media. It stays read elsewhere.
The write has a corner where two related parts hold one period, so a
lowering and a raising need not be answered alike there, and the common
moves of two differences need not add up.

**What stays supplied.** The medium, whose pairs say which units an
emission steps. The rise, which fixes every weight of the average, the
drift and the spread. The quarter of the gate, which the least time
between two parts with no relation reads.

**The premise that a rate in the steps of a medium would need.** That no
part reach beyond a bounded count of steps, and that no relation join two
parts, or that a relation carry with a delay. The law holds parts of any
size, a whole medium that emits as one among them, and its flow acts at
once. The founding document asks for neither premise.

**Solved on cases.** The [tests](../tests/operators/test_floor_influence.py)
hold each.

- *Two units alone.* The average gives the delays of Proposition 51, the
  sums of the powers of `-1/g`, and the two end with `g / (1 + g)` of the
  first move.
- *Units in turn on a complete medium,* three, five and twelve of them.
  After one emission is moved every other unit moves by `1 - 1/g` of it
  until that unit emits again, so two gaps move in each round, and they
  shrink by `g ** -n` in a period.
- *A row in turn.* After one emission is moved by one, the moves of 300
  rounds add up to one, their mean place is the drift times the rounds
  and their variance the spread times the rounds, to nine digits. The
  unit `k` steps against the sense of the emissions is still until the
  round `k`.
- *Three units alone on a complete medium,* a third of a period apart, in
  the exact model. A unit that is lowered emits sooner by 0.928 of the
  lowering, the two others first move a third and two thirds of a period
  after that emission, and the three end with a third of the lowering
  each. The 178 emissions that follow move as the average gives, within
  `2e-16`.
- *A ring of 12 units in two arcs* of nine and of three, which hold no
  relation. The other arc first moves 0.334 or 0.666 of a period after
  the emission that carries a difference. Lowered, the unit at its level
  in the arc of three leaves 0.739 of the lowering as the common move,
  and its two neighbours 0.153 and 0.160. The unit at its level in the
  arc of nine comes sooner by 0.938 and leaves the ring later by 0.026.
  Five units of that arc leave less than a millionth. A lowering and a
  raising are answered alike.
- *A complete medium of 12 units in three parts,* with one unit related
  to seven. The relation passes at once: 0.115 of the lowering of that
  unit arrives at the first emission of the seven, a tenth of a period
  on, and each of the seven moves the first emission of that unit by
  `2e-4` to `4e-3`. A lowering and a raising of that unit differ by 0.77
  of the largest move. Lowered, it comes sooner by 0.775 and leaves the
  medium later by 1.158.
- *The bound of the flow.* On a ring of ten units of unequal rates with
  every relation at 0.3, no entry of the flow is zero and none passes the
  bound, at four times from 0.05 to 3.

<a id="floor-rule-influence-seen"></a>
## Seen before the declared reading

Pilots of 2026-12-09, on runs from the starts 0 and 1, which no declared
table uses. Their moves are those of the first order, carried by the
[passage](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-difference) of the law.

- *The torus of 36 units.* Of 48 runs 36 settle, in 2 to 10 parts. In the
  27 units that hold no relation the average gives the move of 297
  emissions within `4e-15`. No emission moves before its part can
  differ. Inside a related set the first share at a unit of another part
  falls with the relations between: `8e-5`, `2e-5`, `9e-6`, `2e-6` and
  `1e-7` in the median at one to five relations. Half of the common move
  arrives 3, 8 and 11 periods after the lowering in the median, at a unit
  of the part of the source, one part away and two.
- *What a lowering leaves.* The largest common move of a run is 0.20 to
  0.82 of the lowering, and two to seven units of the 36 leave nine
  tenths of the common moves of a run. For half of the units the largest
  move of any emission is under six thousandths of the lowering. In each
  of the 36 runs one unit of each part, and no other, moves its own next
  emission by half the lowering or more, and those units leave 0.48 to
  0.94 of the common moves of a run, 0.79 in the median. Two units in
  three, once lowered, make their own part emit later.
- *The two signs.* A lowering and a raising differ by 0.008 of the
  largest move in the median, and by more than 0.056 for one source in
  ten. On a complete medium with related parts they differ by 0.13 to
  0.87. The
  common moves of the units of a run then do not add up as one shift of
  the medium would: a first form of this reading took them for weights
  that add up to one, and that statement is not made.
- *A ring of 48 units,* from the start 0. Of 24 runs 16 settle, in two to
  seven arcs, and eight emit as one. For 57 in a hundred of the couples
  of two units of one arc the first emission of the arc moves by less
  than can be read, as the bound of the flow gives for a source far from
  the unit at its level. Half of the common move arrives 1, 6 to 11, 14 to 21
  and 26 to 28 periods after the lowering, in the median, with no part
  between, one, two and three. The media at hand hold few parts, so no
  count of parts beyond three is read.
- *The passage against the exact model.* A twin of the exact model with
  one form lowered by a ten-thousandth gives the moves of the passage
  within six parts in a hundred thousand of the largest.

**A rehearsal of the whole reading.** The module of the table below read
the 36 settled runs of the pilot of the torus, in 1 minute 24 seconds
with eleven workers. The cone holds in 36 runs of 36. Of 1,037 couples of
a unit and a part of its related set within three relations, 996 move at
the first emission. One common move is reached by 1,265 lowerings of
1,296. The nine runs none of whose parts is related hold 684 arrivals,
none inside the quarters, the nearest 0.002 of a period from them. The 36
twins emit in the order of their medium and the passage gives each.

<a id="floor-rule-influence-reading"></a>
## The reading, declared before any run

**The table.** The 59 settled runs of the torus of 36 units of the
[reading of the moves](FLOOR_WINDINGS.md#floor-rule-moves-outcome), from
the starts 2, 3 and 4. Each is prepared in the state that that reading
stored: its pairs, its order, its gaps and the rates of its units after
their emissions. No run is made again. Every unit of every run is a
source in turn, which gives 2,124 lowerings.

**What is read.** The medium is opened just after the part of the source
has emitted. The form of the source is lowered, to first order, and the
difference is carried by the passage of the law over 200 cycles. The move
of every emission of every unit is read, in periods over the share of the
lowering. An emission *moves* when that share is above `1e-12`. The third
statement of Proposition 51 gives, for every part, the instant from which
it can differ. The moves of the end *are one* when those of the last
emissions of the 36 units agree within a hundredth of the largest move of
that lowering, and a lowering *leaves* a common move when that move is a
hundredth of the largest or more. A count of parts between is read when
it holds twenty couples or more. The same difference is carried with the
form raised. For the first unit of the first part of each run a twin of
the exact model, with that form lowered by a ten-thousandth, is followed
over four cycles.

| Regularity | Criterion |
| --- | --- |
| B1. The cone | In every run and for every source, no emission of a part moves before the instant from which that part can differ. |
| B2. At the first instant | Of the couples of a source and another part of its related set that stands within three relations of it, the first emission of the part after the lowering moves in at least nine in ten. |
| B3. Falls with the relations | Over the couples of a source and a unit of another part of its related set, the median first share is smaller at each count of relations between them, from one to five. |
| B4. One common move | The moves of the end are one in at least nine lowerings in ten. |
| B5. Later with the parts between | Over the lowerings that leave a common move, the median time at which the move of a unit first reaches half of it is longer one part away than in the part of the source, and longer still two parts away. |
| B6. The average | In every run, every emission of a unit that holds no relation moves as the first statement of Proposition 60 gives, within `1e-9` of the largest move. |
| B7. Four parts in a period | In every run none of whose parts is related to another, a part that stands `k` parts away first moves `k` quarters of a period or more after the emission that carries the difference. |

Recorded with no criterion: the first emissions that move by the
relations between a source and a part, beyond three; the time at which a
unit first moves by more than a hundredth, a ten-thousandth and a
millionth of the lowering, by the steps of the torus and by the parts
between; the time to half of the common move by the steps; the least
margin over the quarters; the largest move over the lowering; the miss
between a lowering and a raising; the twins that emit in the order of
their medium and those that the passage gives; the runs with a source
whose moves are not one; and for the others the largest common move of a
run, the units that leave nine tenths of its common moves, those whose
lowering leaves the medium later and the sum of the common moves. A
script written before the runs are read counts, beside these, the units
that move their own next emission by half the lowering or more and what
they leave, and the same tables by cell and by relation.

**How the reading is decided.** B1 and B7 check the bound between parts
with no relation, and B2 and B3 what passes through a relation. The
second outcome of the [program](RESEARCH_PROGRAM.md#research-current-question)
holds if the four hold: a difference moves a related set at the first
instant, by a share that falls with the relations, and only the
boundaries with no relation bound it, in parts for each period. The first
outcome holds if B2 fails because the first emissions inside a related
set stay still in the order of the relations between. The third holds if
B3 and B5 both fail. If B1 fails, a difference passes in a way that the
proposition does not name, which is reported as found. B4 and B5 answer
what a medium keeps of a difference and when its bulk arrives, and B6
checks the first statement on the units that the runs leave with no
relation.

**Stated before the runs.**

- B1, B6 and B7 are expected to hold in every run. They follow from
  statements that are proved, so they are read as checks of the reading.
- B2 is expected in more than nine couples in ten and not in all: the
  rehearsal gives 96 in a hundred, and a part whose unit at its level
  stands far from the source moves by less than can be read.
- B3 is expected, with medians near those of the pilot.
- B4 is expected in more than nine lowerings in ten and not in all: one
  run of the rehearsal holds a source whose moves are not one after 200
  cycles.
- B5 is expected, near 3, 8 and 11 periods.
- The second outcome is expected.
- One unit of each part is expected to move its own next emission by
  half the lowering or more, in every run, and those units to leave most
  of the common moves. It is recorded, with no criterion.
- Not known: the least margin over the quarters; how many runs hold no
  related parts; whether a twin emits in another order; the largest miss
  between the two signs; how few units leave nine tenths of the common
  moves of a run.

**The duration.** Measured before launching, on the rehearsal: 1 minute
24 seconds for 36 runs with eleven workers. The 59 runs are estimated at
two to four minutes.

<a id="floor-rule-influence-outcome"></a>
## The outcome of the reading

The 59 runs were read once, on 2026-12-09, in 2 minutes 41 seconds with
eleven workers. None broke.

| Regularity | Outcome |
| --- | --- |
| B1. The cone | 59 runs of 59. Holds: of the 4,932 emissions made before their part can differ, none moves. |
| B2. At the first instant | 1,453 couples of 1,471. Holds. |
| B3. Falls with the relations | Holds: `1.6e-4`, `4.2e-5`, `1.0e-5`, `1.9e-6` and `1.4e-7` in the median, at one to five relations. |
| B4. One common move | 2,111 lowerings of 2,124. Holds. |
| B5. Later with the parts between | Holds: 2.0, 7.6 and 12.2 periods in the median, in the part of the source, one part away and two. |
| B6. The average | 59 runs of 59. Holds: the 7,565 emissions of the 38 units that hold no relation move as the average gives, within `6e-15` of the largest move. |
| B7. Four parts in a period | The 16 runs none of whose parts is related to another. Holds: of 792 arrivals the nearest comes 0.006 of a period after the quarters. |

**The second outcome holds.** A difference moves a set of related parts
at the first instant, by a share that falls with the relations between
two units, and only the boundaries with no relation bound it, a quarter
of a period each. The law has no largest rate in the steps of its medium.
Between parts that hold no relation it has one, four parts in a period,
which the quarter of the gate fixes.

**Recorded.** These counts were written by a script made before the runs
were read.

- *The runs.* They hold 2 to 18 parts. In 16 of the 59 no two parts are
  related, 11 of them at a full conductance of 0.3 written at a share of
  0.1.
- *The first instant, by the relations between a source and a part.* 510
  first emissions of 513 move at one relation, 499 of 504 at two, 444 of
  454 at three, 311 of 327 at four and 196 of 227 at five. Beyond, 87 of
  116, 36 of 67 and 12 of 36.
- *The first passing of a share.* A millionth of the lowering first
  passes in 1.0, 1.45, 1.87 and 2.24 periods in the median, with no part
  between, one, two and three, and it passes in 97 couples in a hundred
  or more. A ten-thousandth passes in 1.0, 1.56, 2.31 and 3.13 periods,
  in 74 to 94 couples in a hundred. A hundredth passes in 1.0, 3.1, 7.0
  and 8.5 periods, in 27 to 69 in a hundred. By the steps of the torus,
  from one to six, a millionth passes in 1.0 to 1.36 periods and a
  hundredth in 1.0 to 2.6.
- *The time to half of the common move.* By the steps, from one to six:
  3.0, 4.0, 5.0, 5.5, 6.3 and 6.6 periods. At three parts between, 15.1
  periods over 115 couples. No couple that is read fails to reach half.
- *Arrivals where no two parts are related.* One part away a difference
  first moves an emission 0.256 to 0.744 of a period after the emission
  that carries it, 0.575 in the median, over 736 arrivals. Two parts
  away, 0.625 to 1.375 of a period, 1.17 in the median, over 56.
- *The unit at its level.* In each of the 59 runs one unit of each part,
  and no other, moves its own next emission by half the lowering or
  more. Those units leave 0.47 to 0.95 of the common moves of a run,
  0.79 in the median, over the 58 runs whose lowerings all end as one.
  Of the 2,124 lowerings 697 make the part of the source emit sooner
  and 1,427 later.
- *What a lowering leaves.* Of the 2,124 lowerings 1,405 leave a common
  move, 1,272 of them sooner and 133 later. The largest common move of
  a run is 0.15 to 0.82 of the lowering, 0.48 in the median. Nine tenths
  of the common moves of a run are left by 3 to 13 units of the 36: by
  four units in 18 runs, by five in 13 and by six in nine. The common
  moves of the 36 units of a run add up to 0.98 to 1.10 of one lowering,
  sooner, 1.02 in the median.
- *The largest move.* For half of the lowerings no emission moves by
  more than 0.0057 of the lowering. The largest move is 2.18 of it.
- *The two signs.* A lowering and a raising differ by 0.0066 of the
  largest move in the median, by more than 0.044 for one source in ten
  and by 0.155 at the most. They do not differ in the median of the
  cell in which 11 runs of 15 hold no related parts.
- *The twins.* The 59 twins emit in the order of their medium, and the
  passage gives each, within `4e-4` of the largest move.
- *A run that is slow.* In one run of seven parts, at a full conductance
  of 0.1 written at a share of 0.1, the moves of 13 lowerings are not
  one after 200 cycles: they agree within 0.023 of the largest move.
- *Inside the part of the source* the first share is `3.8e-3`,
  `3.1e-3`, `2.7e-3`, `2.3e-3` and `1.7e-3` in the median at one to five
  relations.

**Read after the outcome.** None of this was declared.

- *Inside each run.* Half of the common move arrives later one part away
  than in the part of the source in each of the 59 runs. Of the 23 runs
  with twenty couples at no part between, at one and at two, 18 are in
  that order. The first part between adds 6.4 periods in the median and
  the second 3.3.
- *By the parts of a run.* The median time to half of a run is 4.0
  periods in the runs of two to four parts, near seven in those of five
  to eight and 7.8 to 8.8 in those of nine to 18.
- *The largest moves.* Seven lowerings of 2,124 move an emission by more
  than the lowering. The two largest are one unit of a part of 34, in a
  medium of three parts at a full conductance of 0.3, from two starts
  that ended in one state.
- *By the full conductance.* The first share at one relation is `1.3e-4`
  in the median at 0.1 and `2.3e-4` at 0.3.
- *A run with two units alone.* In one run of four parts, none related
  to another, the two units that hold no relation come sooner by 0.92
  and 0.93 of their lowering and leave no common move. The unit at its
  level of the part of thirty leaves 0.49 of its lowering, and that of
  the part of four 0.02. A
  [test](../tests/operators/test_floor_influence.py) with the slow marker
  solves that run again from what the reading stored, and a second one a
  run with related parts.

**Against what was stated before the runs.**

- B1, B6 and B7 hold in every run, as expected.
- B2 was expected in more than nine couples in ten and not in all. It
  holds in 98.8 in a hundred.
- B3 holds, as expected. Its medians at one and two relations are twice
  those of the pilot, and those at three to five are near them.
- B4 was expected in more than nine lowerings in ten and not in all. It
  fails for 13 lowerings, of one run.
- B5 holds, as expected. Its times were expected near 3, 8 and 11
  periods and are 2.0, 7.6 and 12.2: the first is shorter by a period.
- The second outcome holds, as expected.
- One unit of each part was expected to move its own next emission by
  half the lowering or more in every run. It does in the 59.
- What was not known. The least margin over the quarters is 0.006 of a
  period. Sixteen runs hold no related parts. No twin emits in another
  order. A lowering and a raising differ by 0.155 of the largest move at
  the most. Three to 13 units leave nine tenths of the common moves of
  a run.

**What this decides.** A settled medium bounds an influence in three
ways, and none of them is a rate in the steps of the medium.

Between parts that hold no relation a difference passes at an emission,
a quarter of a period after the last one or more: four parts in a period
at the most. That rate is the reciprocal of the quarter of the gate, and
it is the one largest rate that the law holds. A unit with no relation
takes at each emission the share `1 - g ** -p` of the move that reaches
it, so what passes is an average and never grows.

Inside a set of related parts nothing bounds the first of a difference.
The flow passes it at once, by a share that the relations between two
units divide, about a ten-thousandth at one relation and a ten-millionth
at five, and the units of one part move as one whatever the steps
between them. That is the simultaneity of the founding document, with
its measure.

The bulk of a difference arrives late. A millionth of a lowering passes
one part away in a period and a half, and half of what the medium will
keep takes seven or eight periods, and twelve two parts away. In the end
every emission holds one move, and the medium keeps no trace of where
the difference fell. What it keeps depends on the unit that was lowered.
One unit of each part, the one at its level, sets the instant of its
part, and those units leave four fifths of the common moves of a run.

What stays supplied. The medium, whose pairs say which units an emission
steps. The rise, of which every weight of the average is a function, and
the quarter of the gate. The premise that a rate in the steps of a
medium would need: parts of a bounded reach that hold no relation, or a
relation that carries with a delay. And how fast the bulk of a
difference arrives where parts hold relations, which is read on three
counts of parts and not derived.

What the outcome hands on. To objects (E6): a part answers as one unit,
with one unit that sets its instant, and a difference leaves a set of
related parts only at an emission and as an average, so nothing carries
it far unchanged. To resistance (E7): the answer of a medium to a
lowering is the common move that it leaves, which is most for the unit
at its level of each part, small and of either sign for the others, and
not the same for the two signs where two parts hold a relation. To
statistics (E9): a reader that does not know which unit was lowered
cannot tell what the medium keeps, since a few units of 36 leave nine
tenths of it. To nearness (E4): the count of parts between two units
orders the arrival of a difference, and the supplied pairs fix that
count. To the supplied numbers (E10): the largest rate is the reciprocal
of the quarter of the gate, and the weights, the drift and the spread of
the average are functions of the rise alone.

Limits. The 59 settled runs of one table, on one torus of 36 units, with
the exchange on the pairs, and three parts between two units at the
most. The moves are those of the first order, read for a lowering, over
200 cycles, and a share under `1e-12` is not read. The control is one
twin for each run, over four cycles. The average is checked on 38 units.
The one move to which a medium of units with no relation tends is proved
for a settled one, whose instants repeat.
The times to half are read on the 1,405 lowerings that leave a common
move. Media of many small parts were not run, and the rings of 48 units
are pilots. The 59 states are those that the write as it stands reached.
Each holds one rhythm, where the write
[adopted on 2026-12-09](FLOOR_PROPORTIONS.md#floor-rule-proportions-adopted)
is equal to it, so the reading is the same under both, and that write
reaches other states from some of the same starts.

<a id="floor-rule-influence-engine"></a>
## The average in the research law

The [test](../tests/operators/test_floor_influence_engine.py) runs three
units on a triangle twice in `run_floor_resonance`, with the exchange and
the memory. They emit a third of a period apart and hold no relation in
either run. In the second run one unit starts two hundredths of its turn
down its fall, and in a slow case as much behind.

- That unit emits sooner by its start over `g ** 2`, the rate that it
  then has, and the two emissions made before it stay where they were.
- Each of the two others first takes 0.074 of that move, the weight of
  the last pair to emit.
- Every later emission moves as the first statement of Proposition 60
  gives, from its own last move and the moves of its two pairs in their
  order, within `1e-9` of the clock of the law. No later move is larger
  than the first.
- In the slow case a difference of two gaps shrinks by `g ** -3` in each
  period, the sixth statement of Proposition 51.

Each emission executes the registered Emission (AL). At each step of the
exchange the unit that did not emit executes the registered Expansion
(VAL) at the registered rise, with its form part off, and then the
registered Coherence (IL), and the emitter the registered Silence (SHA)
at the reciprocal factor, all under live grammar. The exchange and the
memory are rules of the research law, and no engine contract, grammar
rule or selector changes.

Limits. Three units of one rate. The average reads no size of a move
while the order of the emissions stays, so it is read on a move of two
hundredths of a turn and not on a small one. No medium with a relation
runs in this test.
